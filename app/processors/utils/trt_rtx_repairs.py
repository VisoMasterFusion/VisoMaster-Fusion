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
        v.type.tensor_type.elem_type == _FLOAT16 for v in (*graph.input, *graph.output)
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
    the face. GPEN names them; GFPGAN adds a stored one-channel picture. Externally
    simplified models can merge the layers of the style network into Gemm nodes
    without a name: these get one here.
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


def _walk_back(producers: dict[str, Any], name: str, *ops: str) -> list[Any]:
    """The chain of nodes that makes ``name``, last one first; raises if it differs."""
    chain = []
    for op in ops:
        node = producers.get(name)
        if node is None or node.op_type != op:
            raise RuntimeError(f"Unexpected GPEN file: {op} expected before {name}.")
        chain.append(node)
        name = node.input[0]
    return chain


def _compute_constants(model: Any) -> Any:
    """Computes once the nodes that do not depend on the picture.

    onnxruntime can do it too, but it also moves other nodes around, and not in the
    same way on every computer: the layers could no longer be recognised.
    """
    from onnx import helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    graph = model.graph
    constants = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    left = []
    for node in graph.node:
        if any(name and name not in constants for name in node.input):
            left.append(node)
            continue
        alone = helper.make_graph(
            [node],
            "constant",
            [helper.make_empty_tensor_value_info(name) for name in node.input if name],
            [helper.make_empty_tensor_value_info(name) for name in node.output],
        )
        values = ReferenceEvaluator(
            helper.make_model(alone, opset_imports=model.opset_import)
        ).run(None, {name: constants[name] for name in node.input if name})
        for name, value in zip(node.output, values):
            constants[name] = value
            graph.initializer.append(numpy_helper.from_array(value, name))
    del graph.node[:]
    graph.node.extend(left)
    return model


def _efficient_gpen(model: Any) -> tuple[Any, set[str]]:
    """The same network, written so that the card can run it fast.

    - Each blur reorders the whole picture several times to filter one channel at a
      time: it becomes one grouped convolution.
    - The style of the face multiplies the weights of the convolutions, so TensorRT
      cannot prepare them. It multiplies the picture instead, which gives the same
      product, and the weights become constant.

    Returns the model and the names of the nodes to keep in FP32: the style numbers.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph
    constants = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    shapes = {
        value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
        for value in [*graph.value_info, *graph.input, *graph.output]
    }
    producers, users = _producers(graph), _users(graph)
    replaced: dict[int, list[Any]] = {}
    precise: set[str] = set()

    def constant(value: Any) -> str:
        name = f"efficient_constant_{len(graph.initializer)}"
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def ints(node: Any, attribute: str) -> list[int]:
        return next(list(a.ints) for a in node.attribute if a.name == attribute)

    for index, node in enumerate(graph.node):
        if node.op_type not in ("Conv", "ConvTranspose"):
            continue
        source, weights = node.input[0], node.input[1]
        name = f"efficient_{index}"

        if weights in constants:
            kernel = constants[weights]
            if kernel.shape != (1, 1, 4, 4):
                continue
            # onnxruntime may or may not have grouped the changes of order at each end.
            made_by = producers.get(source)
            chain = _walk_back(
                producers,
                source,
                *(["Reshape"] if made_by and made_by.op_type == "Reshape" else []),
                *("Transpose", "Slice", "Slice", "Pad", "Reshape", "Pad"),
            )
            made_by = producers.get(chain[-1].input[0])
            order = ["Transpose", "Reshape"]
            if made_by and made_by.op_type == "Reshape":
                order.reverse()
            picture = _walk_back(producers, chain[-1].input[0], *order)[-1].input[0]
            border, zeros = (
                ints(step, "pads") for step in chain if step.op_type == "Pad"
            )
            (reshape,) = users[node.output[0]]
            if reshape.op_type != "Reshape" or not np.allclose(
                kernel, kernel[:, :, ::-1, ::-1]
            ):
                raise RuntimeError("Unexpected GPEN file: other kind of blur.")
            channels = shapes[picture][1]
            inputs = [picture, constant(np.repeat(kernel, channels, 0))]
            common = {"name": name, "group": channels, "kernel_shape": [4, 4]}
            sides = [border[1], border[2], border[5], border[6]]
            if not any(zeros):
                blur = helper.make_node(
                    "Conv", inputs, reshape.output, pads=sides, **common
                )
            elif zeros[8] == zeros[10] == sum(zeros) / 2 == 1 and sides == [2, 2, 1, 1]:
                blur = helper.make_node(
                    "ConvTranspose",
                    inputs,
                    reshape.output,
                    strides=[2, 2],
                    pads=[1, 1, 1, 1],
                    **common,
                )
            else:
                raise RuntimeError("Unexpected GPEN file: other enlargement.")
            replaced[id(reshape)] = [blur]
            continue

        if node.op_type == "ConvTranspose":
            chain = _walk_back(producers, weights, "Reshape", "Transpose")
            weights = chain[-1].input[0]
        weights = _walk_back(producers, weights, "Reshape")[0].input[0]
        while producers[weights].op_type == "Reshape":
            weights = producers[weights].input[0]
        product = _walk_back(producers, weights, "Mul")[0]
        normalized = product.input[0] not in constants
        if normalized:
            product = _walk_back(producers, product.input[0], "Mul")[0]
        kernel = constants[product.input[0]][0].astype(np.float32)
        style = _walk_back(producers, product.input[1], "Reshape")[0].input[0]
        out_channels, in_channels = kernel.shape[:2]
        if shapes[style] != [1, in_channels]:
            raise RuntimeError("Unexpected GPEN file: other kind of style.")

        nodes: list[Any] = []

        def add(op: str, inputs: list[str], suffix: str, **attributes: Any) -> str:
            output = f"{name}_{suffix}"
            nodes.append(
                helper.make_node(op, inputs, [output], name=output, **attributes)
            )
            return output

        if normalized:
            # The style is brought to a size of 1 first, or the picture could pass
            # the largest FP16 number. The normalisation cancels that change.
            size = add("Mul", [style, style], "square")
            size = add("ReduceMean", [size], "mean", axes=[1], keepdims=1)
            size = add("Add", [size, constant(np.float32(1e-12))], "mean_safe")
            style = add("Div", [style, add("Sqrt", [size], "size")], "unit")
            total = add("Mul", [style, style], "unit_square")
            energy = (kernel.astype(np.float64) ** 2).sum((2, 3)).T
            total = add(
                "MatMul", [total, constant(energy.astype(np.float32))], "energy"
            )
            total = add("Add", [total, constant(np.float32(1e-8))], "energy_safe")
            norm = add("Reciprocal", [add("Sqrt", [total], "norm")], "scale")
            norm = add(
                "Reshape",
                [norm, constant(np.array([1, out_channels, 1, 1], np.int64))],
                "scale_4d",
            )
        style = add(
            "Reshape",
            [style, constant(np.array([1, in_channels, 1, 1], np.int64))],
            "style_4d",
        )
        precise |= {n.name for n in nodes}
        styled = add("Mul", [source, style], "styled")
        if node.op_type == "ConvTranspose":
            kernel = kernel.transpose(1, 0, 2, 3)
        output = f"{name}_conv" if normalized else node.output[0]
        convolution = helper.make_node(
            node.op_type, [styled, constant(kernel)], [output], name=f"{name}_conv"
        )
        convolution.attribute.extend(node.attribute)
        nodes.append(convolution)
        if normalized:
            nodes.append(
                helper.make_node(
                    "Mul", [output, norm], node.output, name=f"{name}_scaled"
                )
            )
        replaced[id(node)] = nodes

    if not replaced:
        raise RuntimeError("Unexpected GPEN file: nothing to rewrite.")
    nodes = [new for node in graph.node for new in replaced.get(id(node), [node])]
    del graph.node[:]
    graph.node.extend(nodes)
    _drop_unused_nodes(graph)
    _sort_nodes(graph)
    used = {name for node in graph.node for name in node.input}
    kept = [i for i in graph.initializer if i.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]
    for index, node in enumerate(graph.node):
        node.name = node.name or f"unnamed_{index}"
    # The numbers of the style network have no height and width.
    model = onnx.shape_inference.infer_shapes(model)
    pictures = {
        value.name
        for value in [*model.graph.value_info, *model.graph.output]
        if len(value.type.tensor_type.shape.dim) == 4
    }
    precise |= {n.name for n in model.graph.node if not pictures.intersection(n.output)}
    return model, precise


def _sort_nodes(graph: Any) -> None:
    """Puts every node after the ones it depends on, as the format requires."""
    waiting, known = list(graph.node), {i.name for i in graph.initializer}
    known |= {i.name for i in graph.input} | {""}
    ordered = []
    while waiting:
        ready = [n for n in waiting if known.issuperset(n.input)]
        if not ready:
            raise RuntimeError("The rewritten model has a loop.")
        ordered += ready
        known.update(name for node in ready for name in node.output)
        done = {id(node) for node in ready}
        waiting = [node for node in waiting if id(node) not in done]
    del graph.node[:]
    graph.node.extend(ordered)


def _rewritten_gpen(path: str) -> tuple[Any, set[str]]:
    """``_efficient_gpen`` of the file as it is published."""
    import onnx

    model = onnx.load(path)
    constants = {i.name for i in model.graph.initializer}
    for graph_input in list(model.graph.input):  # the file lists its weights there
        if graph_input.name in constants:
            model.graph.input.remove(graph_input)
    return _efficient_gpen(_compute_constants(model))


def gpen_fp32(path: str) -> Any:
    """GPEN for the classic TensorRT, whose FP16 engines of it give wrong pictures."""
    return _rewritten_gpen(path)[0]


def gpen_fp16(path: str, gpu_id: int = 0) -> Any:
    """FP16 copy of GPEN, two to three times faster than the file as it is written."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    try:
        model, precise = _rewritten_gpen(path)
    except (RuntimeError, KeyError, ValueError, StopIteration) as error:
        print(f"[WARN] GPEN keeps its original form: {error}")
        return style_fp16(path, gpu_id)
    model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=_FP32_OPS,
        node_block_list=sorted(precise),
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


def motion_extractor(
    path: str, _gpu_id: int = 0, *, allow_already_converted: bool = False
) -> Any:
    """TensorRT RTX gives wrong values when it groups a linear layer applied to the
    last axis with what follows. The same layer as a 1x1 convolution is right."""
    import onnx
    import onnx.version_converter
    from onnx import helper, numpy_helper

    model = onnx.load(path)
    opset = next(
        (imp.version for imp in model.opset_import if imp.domain in ("", "ai.onnx")),
        None,
    )
    if opset != 20:
        model = onnx.version_converter.convert_version(model, 20)
    graph = model.graph
    constants = {i.name: i for i in graph.initializer}
    users = _users(graph)
    layers = [n for n in graph.node if n.op_type == "MatMul" and "pwconv" in n.name]
    if not layers:
        if allow_already_converted:
            return model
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


def _round_channels(graph: Any, side: int = 64) -> None:
    """Fills the largest convolutions of the PerformRecast warping up to round sizes.

    The card runs 282 or 50 channels much more slowly than 288 or 64. The channels added
    here hold zeros, with weights of zero: the real ones are computed as before.
    ``side`` is the height and the width of the volumes.
    """
    import numpy as np
    from onnx import helper, numpy_helper

    weights = {i.name: i for i in graph.initializer}
    producers = _producers(graph)
    convolutions = {
        tuple(weights[n.input[1]].dims): n
        for n in graph.node
        if n.op_type == "Conv" and n.input[1] in weights and len(n.input) == 3
    }
    first = convolutions[64, 250, 3, 3, 3]
    last = convolutions[282, 282, 3, 3, 3]
    mask = convolutions[50, 282, 7, 7, 7]
    occlusion = convolutions[1, 282 * 16, 7, 7]
    join = producers[last.input[0]]  # 32 channels, then the 250 that ``first`` reads
    activation = producers[mask.input[0]]
    flat = producers[occlusion.input[0]]  # the 16 slices of each channel in a row
    if (
        (join.op_type, activation.op_type, flat.op_type)
        != ("Concat", "Relu", "Reshape")
        or join.input[1] != first.input[0]
        or activation.input[0] != last.output[0]
        or flat.input[0] != mask.input[0]
        or {n.name for n in _users(graph)[last.output[0]]} != {activation.name}
        or {n.name for n in _users(graph)[mask.input[0]]} != {mask.name, flat.name}
        or mask.output[0] in {output.name for output in graph.output}
    ):
        raise RuntimeError("the warping file is not the expected one")

    def constant(name: str, value: Any) -> str:
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def widen(node: Any, outputs: int, inputs: int) -> None:
        for index, position in enumerate(node.input[1:3], 1):
            value = numpy_helper.to_array(weights[position])
            shape = [outputs, inputs, *value.shape[2:]][: value.ndim]
            wider = np.zeros(shape, value.dtype)
            wider[tuple(slice(size) for size in value.shape)] = value
            node.input[index] = constant(f"{node.name}_wider_{index}", wider)

    widen(first, 64, 256)
    widen(last, 288, 288)
    widen(mask, 64, 288)
    widen(occlusion, 1, 288 * 16)
    flat.input[1] = constant("wider_flat_shape", np.int64([1, 288 * 16, side, side]))
    zeros = constant("empty_channels", np.zeros((1, 6, 16, side, side), np.float32))
    graph.node.append(
        helper.make_node(
            "Concat", [first.input[0], zeros], ["wider_input"], "wider_input", axis=1
        )
    )
    first.input[0] = join.input[1] = "wider_input"
    result, mask.output[0] = mask.output[0], "wider_mask"
    cut = [
        constant(f"mask_{name}", np.int64([value]))
        for name, value in (("from", 0), ("to", 50), ("axis", 1))
    ]
    graph.node.append(
        helper.make_node("Slice", ["wider_mask", *cut], [result], "real_mask")
    )
    used = {name for node in graph.node for name in node.input}
    for index in reversed(range(len(graph.initializer))):
        if graph.initializer[index].name not in used:
            del graph.initializer[index]
    del graph.value_info[:]
    _sort_nodes(graph)


def recast_warping(path: str, gpu_id: int = 0) -> Any:
    """FP16 copy of the PerformRecast warping, for one face: about a third faster.

    Clean ``onnx-v2`` exports bypass constant folding while still padding the
    250/282/50 convolutions to Tensor-Core-friendly 256/288/64 channel counts
    (bit-for-bit identical output). Legacy ``onnx-v1`` exports are folded first.
    """
    import onnx

    try:
        model = performrecast_warping_fp32(path)
        _round_channels(model.graph)
    except (RuntimeError, KeyError, ValueError, IndexError) as error:
        print(f"[WARN] PerformRecast keeps its original form: {error}")
        model = onnx.load(path)
    return _to_mixed_fp16(
        model,
        op_block_list=[*_FP32_OPS, "CumSum"],
    )


def recast_motion(path: str, _gpu_id: int = 0) -> Any:
    """FP16 copy of the PerformRecast motion extractor.

    Its response normalisation overflows in FP16, and TensorRT RTX gives wrong values
    when everything is in FP32: only the layers with weights go to FP16.
    """
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(path)
    others = {node.op_type for node in model.graph.node}
    others -= {"Conv", "MatMul", "Gemm", "Constant"}
    model = convert_float_to_float16(
        model, keep_io_types=True, op_block_list=sorted(others)
    )
    _remove_fp16_round_trips(model.graph)
    return model


def tufa_landmarks(path: str, _gpu_id: int = 0) -> Any:
    """FP16 copy of the TUFA landmark models.

    TensorRT RTX gives wrong values for the attention of their decoder in FP16 (CUDA
    does not): the products before and after its softmax stay in FP32 with it.
    """
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(path)
    graph = model.graph
    producers, users = _producers(graph), _users(graph)
    attention = [
        n for n in graph.node if n.op_type == "Softmax" and "/Decoder/" in n.name
    ]
    if not attention:
        raise RuntimeError("Unexpected TUFA file: no attention in the decoder.")
    kept = set()
    for softmax in attention:
        before = producers[softmax.input[0]]
        kept |= {n.name for n in (before, softmax, *users[softmax.output[0]])}
    model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=_FP32_OPS,
        node_block_list=sorted(kept),
    )
    _remove_fp16_round_trips(model.graph)
    return model


def _prune_initializers(graph: Any) -> None:
    """Drop initializers not referenced by any remaining node or graph output."""
    used = {name for node in graph.node for name in node.input if name}
    used |= {output.name for output in graph.output}
    kept = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)


def _fold_graph_constants(model: Any, max_fold_bytes: int = 16 * 1024 * 1024) -> Any:
    """Fold ``Constant`` nodes and pure-constant subgraphs on CPU.

    Lifts ``Constant`` nodes directly into ``initializer`` (avoiding per-node
    evaluator overhead) and evaluates constant ops (e.g. SPADE ``spectral_norm``
    chains, SDPA scales, static coordinate grids) via ``ReferenceEvaluator``.
    Skips outputs larger than ``max_fold_bytes`` so repeated broadcast grids do
    not bloat the serialized graph.
    """
    import numpy as np
    from onnx import helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    graph = model.graph
    init_names = {i.name for i in graph.initializer}
    for graph_input in list(graph.input):
        if graph_input.name in init_names:
            graph.input.remove(graph_input)

    constants = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    graph_outputs = {o.name for o in graph.output}
    left = []
    for node in graph.node:
        if graph_outputs.intersection(node.output):
            left.append(node)
            continue
        if node.op_type == "Constant":
            val_attr = next((a for a in node.attribute if a.name == "value"), None)
            if val_attr is not None:
                arr = numpy_helper.to_array(val_attr.t)
                constants[node.output[0]] = arr
                graph.initializer.append(numpy_helper.from_array(arr, node.output[0]))
                continue
        non_empty = [name for name in node.input if name]
        if not non_empty or any(name not in constants for name in non_empty):
            left.append(node)
            continue
        try:
            alone = helper.make_graph(
                [node],
                "const_fold",
                [helper.make_empty_tensor_value_info(name) for name in non_empty],
                [helper.make_empty_tensor_value_info(name) for name in node.output],
            )
            values = ReferenceEvaluator(
                helper.make_model(alone, opset_imports=model.opset_import)
            ).run(None, {name: constants[name] for name in non_empty})
            if any(np.asarray(v).nbytes > max_fold_bytes for v in values):
                left.append(node)
                continue
            for name, value in zip(node.output, values):
                arr = np.asarray(value)
                constants[name] = arr
                graph.initializer.append(numpy_helper.from_array(arr, name))
        except Exception:  # noqa: BLE001
            left.append(node)
    del graph.node[:]
    graph.node.extend(left)
    _drop_unused_nodes(graph)
    _prune_initializers(graph)
    return model


def _infer_shapes_safe(model: Any) -> Any:
    """Run ORT symbolic shape inference, falling back to ``onnx.shape_inference``
    for opset-18+ graphs (e.g. ConvNeXtV2 ``ReduceMean``) that ORT's symbolic
    pass does not yet handle."""
    import onnx
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

    del model.graph.value_info[:]
    try:
        return SymbolicShapeInference.infer_shapes(
            model, auto_merge=True, guess_output_rank=True
        )
    except Exception:  # noqa: BLE001
        del model.graph.value_info[:]
        return onnx.shape_inference.infer_shapes(model)


def _pin_batch_and_fold_shapes(model: Any) -> Any:
    """Pin ``batch=1``, infer static shapes, and fold ``Shape(known)`` chains."""
    import numpy as np
    from onnx import numpy_helper
    from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed

    make_dim_param_fixed(model.graph, "batch", 1)
    model = _fold_graph_constants(model)
    model = _infer_shapes_safe(model)
    graph = model.graph
    known_shapes: dict[str, list[int]] = {}
    for value in [*graph.input, *graph.value_info, *graph.output]:
        if value.type.HasField("tensor_type") and value.type.tensor_type.HasField(
            "shape"
        ):
            dims = [d.dim_value for d in value.type.tensor_type.shape.dim]
            if dims and all(v > 0 for v in dims):
                known_shapes[value.name] = dims
    new_nodes = []
    replaced = 0
    for node in graph.node:
        if (
            node.op_type == "Shape"
            and node.input[0] in known_shapes
            and not node.attribute
        ):
            graph.initializer.append(
                numpy_helper.from_array(
                    np.array(known_shapes[node.input[0]], dtype=np.int64),
                    node.output[0],
                )
            )
            replaced += 1
        else:
            new_nodes.append(node)
    if replaced:
        del graph.node[:]
        graph.node.extend(new_nodes)
        model = _fold_graph_constants(model)
        model = _infer_shapes_safe(model)
    return model


def _to_mixed_fp16(model: Any, op_block_list: list[str]) -> Any:
    """Convert ``model`` to FP16 keeping I/O and ``op_block_list`` in FP32."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    converted = convert_float_to_float16(
        model, keep_io_types=True, op_block_list=op_block_list
    )
    _remove_fp16_round_trips(converted.graph)
    _sort_nodes(converted.graph)
    return converted


def is_clean_performrecast_v2(model: Any) -> bool:
    """Return True if a PerformRecast ONNX file is already a clean ``onnx-v2`` export.

    ``onnx-v2`` models already have static ``batch=1`` shapes, full ``value_info``,
    folded spectral-norm weights (<= 4 ``Resize`` ops in SPADE), NCHW ``1x1 Conv2d``
    ConvNeXtV2 blocks (0 ``pwconv`` ``MatMul``), and static 3D warp grids (0 ``Range``,
    0 ``Einsum``). Returning them without redundant constant-folding/re-sorting
    preserves TensorRT-RTX's optimal kernel fusion (e.g. 1.4 ms vs 6.3 ms on M).
    """
    graph = model.graph
    for inp in graph.input:
        dims = inp.type.tensor_type.shape.dim
        if not dims or any(d.dim_value <= 0 for d in dims):
            return False
    for out in graph.output:
        dims = out.type.tensor_type.shape.dim
        if not dims or any(d.dim_value <= 0 for d in dims):
            return False
    if not graph.value_info:
        return False
    resizes = 0
    for node in graph.node:
        if node.op_type in ("Einsum", "Range"):
            return False
        if node.op_type == "MatMul" and "pwconv" in node.name:
            return False
        if node.op_type == "Resize":
            resizes += 1
    return resizes <= 5


def performrecast_spade_fp32(path: str) -> Any:
    """Clean PerformRecast SPADE generator for TensorRT and TensorRT-RTX.

    Folds the 18 ``spectral_norm`` weight chains (~116 MB / 54 runtime ops removed),
    fixes the ``onnx-v1`` corrupted ``'batch'`` output height dim, eliminates all
    12 no-op ``64x64 -> 64x64`` ``Resize`` ops, and deduplicates shared nearest
    ``seg`` upsamples (18 -> 4 ``Resize`` ops, 601 -> 193 nodes). Passes clean
    ``onnx-v2`` exports through untouched.
    """
    import onnx

    model = onnx.load(path)
    if is_clean_performrecast_v2(model):
        return model
    # Fix onnx-v1 dynamic-axes corruption: ['batch', 3, 'batch', 'Sigmoidout_dim_3']
    for out in model.graph.output:
        dims = out.type.tensor_type.shape.dim
        if len(dims) == 4 and dims[2].dim_param == "batch":
            dims[2].ClearField("dim_param")
            dims[2].dim_value = 512

    model = _pin_batch_and_fold_shapes(model)
    graph = model.graph
    shapes = {
        v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
        for v in [*graph.input, *graph.value_info, *graph.output]
        if v.type.HasField("tensor_type")
        and v.type.tensor_type.HasField("shape")
        and all(d.dim_value > 0 for d in v.type.tensor_type.shape.dim)
    }
    rewire: dict[str, str] = {}
    seen_nearest: dict[tuple[str, tuple[int, ...]], str] = {}
    for node in graph.node:
        if node.op_type != "Resize":
            continue
        src = rewire.get(node.input[0], node.input[0])
        in_shape = shapes.get(src)
        out_shape = shapes.get(node.output[0])
        if in_shape and out_shape and in_shape == out_shape:
            rewire[node.output[0]] = src
            continue
        mode = next(
            (a.s.decode() for a in node.attribute if a.name == "mode"), "nearest"
        )
        if mode == "nearest" and out_shape:
            key = (src, out_shape)
            if key in seen_nearest:
                rewire[node.output[0]] = seen_nearest[key]
            else:
                seen_nearest[key] = node.output[0]
    if rewire:
        for node in graph.node:
            for idx, name in enumerate(node.input):
                if name in rewire:
                    node.input[idx] = rewire[name]
        _drop_unused_nodes(graph)
        _prune_initializers(graph)
        _sort_nodes(graph)
    return model


def performrecast_spade_fp16(path: str, _gpu_id: int = 0) -> Any:
    """Folded FP16 copy of PerformRecast SPADE generator (~111 MB)."""
    return _to_mixed_fp16(
        performrecast_spade_fp32(path),
        op_block_list=["Resize", "GridSample", "Range", "CumSum"],
    )


def performrecast_appearance_fp32(path: str) -> Any:
    """Clean PerformRecast DINOv2 appearance extractor for TensorRT / TRT-RTX.

    Replaces ``Einsum('blc->bcl')`` with ``Transpose([0, 2, 1])``, pins
    ``batch=1``, and folds constant SDPA scale / ``Shape`` chains (875 -> 375
    nodes, concrete ``[1, 32, 16, 64, 64]`` output). Passes clean ``onnx-v2``
    exports through untouched.
    """
    import onnx
    from onnx import helper

    model = onnx.load(path)
    if is_clean_performrecast_v2(model):
        return model
    for node in model.graph.node:
        if node.op_type == "Einsum":
            eq = next(
                (a.s.decode() for a in node.attribute if a.name == "equation"), ""
            )
            if eq == "blc->bcl":
                node.op_type = "Transpose"
                del node.attribute[:]
                node.attribute.append(helper.make_attribute("perm", [0, 2, 1]))
    model = _pin_batch_and_fold_shapes(model)
    _sort_nodes(model.graph)
    return model


def performrecast_appearance_fp16(path: str, _gpu_id: int = 0) -> Any:
    """Cleaned FP16 copy of PerformRecast appearance extractor (~179 MB)."""
    return _to_mixed_fp16(
        performrecast_appearance_fp32(path),
        op_block_list=["Resize", "GridSample", "Range", "CumSum"],
    )


def performrecast_motion_fp32(path: str, _gpu_id: int = 0) -> Any:
    """Clean PerformRecast ConvNeXtV2 motion extractor for TensorRT / TRT-RTX.

    Converts ``pwconv`` ``MatMul`` layers to ``1x1 Conv2d`` (avoiding TRT-RTX's
    ``pwconv`` MatMul fusion bug), pins ``batch=1``, and folds shape chains.
    Passes clean ``onnx-v2`` exports through untouched.
    """
    import onnx

    raw = onnx.load(path)
    if is_clean_performrecast_v2(raw):
        return raw
    model = motion_extractor(path, _gpu_id, allow_already_converted=True)
    model = _pin_batch_and_fold_shapes(model)
    _sort_nodes(model.graph)
    return model


def performrecast_warping_fp32(path: str) -> Any:
    """Clean PerformRecast 3D warping module with static batch=1 & folded grids.

    Pins ``batch=1`` and folds constant ``Range``/``Tile`` coordinate-grid and
    ``Shape`` chains (671 -> 89 nodes, concrete 5D ``GridSample`` shapes).
    Passes clean ``onnx-v2`` exports through untouched.
    """
    import onnx

    model = onnx.load(path)
    if is_clean_performrecast_v2(model):
        return model
    model = _pin_batch_and_fold_shapes(model)
    _sort_nodes(model.graph)
    return model


def performrecast_warping_fp16(path: str, _gpu_id: int = 0) -> Any:
    """Folded mixed-precision FP16 copy of PerformRecast warping with round channels."""
    return recast_warping(path, _gpu_id)


# (model, precision the copy computes in) -> function that makes the copy, from the path
# of the model and the CUDA GPU to use. After a change, see trt_rtx.COPY_VERSIONS.
REPAIRS: dict[tuple[str, str], Callable[[str, int], Any]] = {
    ("CodeFormer", "fp32"): lambda path, gpu_id: to_fp32(codeformer(path, gpu_id)),
    ("GFPGANv1.4", "fp16"): style_fp16,
    ("GFPGAN1024", "fp16"): style_fp16,
    ("GPENBFR256", "fp16"): gpen_fp16,
    ("GPENBFR512", "fp16"): gpen_fp16,
    ("GPENBFR1024", "fp16"): gpen_fp16,
    ("GPENBFR2048", "fp16"): gpen_fp16,
    ("FaceLandmarkTUFA98", "fp16"): tufa_landmarks,
    ("FaceLandmarkTUFA314", "fp16"): tufa_landmarks,
    ("LivePortraitMotionExtractor", "fp32"): motion_extractor,
    ("PerformRecastAppearanceFeatureExtractor", "fp16"): performrecast_appearance_fp16,
    ("PerformRecastMotionExtractor", "fp16"): recast_motion,
    ("PerformRecastMotionExtractor", "fp32"): performrecast_motion_fp32,
    ("PerformRecastSpadeGenerator", "fp16"): performrecast_spade_fp16,
    ("PerformRecastWarpingModule", "fp16"): recast_warping,
    ("VQFRv2", "fp16"): vqfr,
}
