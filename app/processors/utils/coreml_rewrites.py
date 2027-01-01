"""Copies of models written with operations that CoreML knows, with the same results.

CoreML takes no tensor of more than five dimensions, no 3D grid sampling and no 3D
convolution here, and it needs from half a minute to several minutes to load the weights
of a Gemm.
"""

import os
import re
import tempfile
from typing import Any

import numpy as np


def _simplified(path: str, fixed: dict[str, int]) -> Any:
    """The model in FP32, sizes fixed and constants computed by ONNX Runtime."""
    import onnx
    import onnxruntime
    from onnx import shape_inference

    from app.processors.utils.trt_rtx_repairs import mostly_fp16, to_fp32

    source: Any = path
    if mostly_fp16(onnx.load(path, load_external_data=False)):
        source = to_fp32(onnx.load(path)).SerializeToString()

    with tempfile.TemporaryDirectory() as folder:
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
        )
        for name, size in fixed.items():
            options.add_free_dimension_override_by_name(name, size)
        options.optimized_model_filepath = os.path.join(folder, "simplified.onnx")
        onnxruntime.InferenceSession(
            source, sess_options=options, providers=["CPUExecutionProvider"]
        )
        model = onnx.load(options.optimized_model_filepath)
    return shape_inference.infer_shapes(model)


def _shapes(graph: Any) -> dict[str, list[int]]:
    shapes = {
        value.name: [size.dim_value for size in value.type.tensor_type.shape.dim]
        for value in [*graph.value_info, *graph.input, *graph.output]
        if value.type.tensor_type.HasField("shape")
    }
    shapes.update({i.name: list(i.dims) for i in graph.initializer})
    return shapes


class _Writer:
    """Replaces the nodes of a graph one after the other, keeping their order."""

    def __init__(self, model: Any) -> None:
        self.graph = model.graph
        self.constants = {i.name: i for i in self.graph.initializer}
        self.shapes = _shapes(self.graph)
        self.nodes: list[Any] = []
        self.count = 0
        self.opset = next(
            (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 13
        )

    def constant(self, value: Any, dtype: Any = np.float32) -> str:
        from onnx import numpy_helper

        name = f"coreml_constant_{self.count}"
        self.count += 1
        self.graph.initializer.append(
            numpy_helper.from_array(np.asarray(value, dtype=dtype), name)
        )
        return name

    def add(self, op: str, *inputs: str, output: str = "", **attributes: Any) -> str:
        from onnx import helper

        name = output or f"coreml_value_{self.count}"
        self.count += 1
        self.nodes.append(
            helper.make_node(op, list(inputs), [name], f"coreml_{name}", **attributes)
        )
        return name

    def reshape(self, value: str, shape: list[int], output: str = "") -> str:
        return self.add("Reshape", value, self.constant(shape, np.int64), output=output)

    def value(self, name: str) -> Any:
        from onnx import numpy_helper

        return numpy_helper.to_array(self.constants[name])

    def finish(self) -> None:
        del self.graph.node[:]
        self.graph.node.extend(self.nodes)
        used = {name for node in self.nodes for name in node.input}
        for index in reversed(range(len(self.graph.initializer))):
            if self.graph.initializer[index].name not in used:
                del self.graph.initializer[index]
        del self.graph.value_info[:]


def _attributes(node: Any) -> dict[str, Any]:
    from onnx import helper

    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _sample_3d(
    w: _Writer,
    volume: str,
    size: list[int],
    grid: str,
    points: list[int],
    output: str,
) -> None:
    """Trilinear sampling with zeros outside, of one volume at N x D x H x W points.

    The slices of the volume, each with a border of zeros, are put one under the other
    in one picture. Two bilinear samplings of it, in the slices before and after each
    point, are then mixed.
    """
    _, channels, depth, height, width = size
    total = int(np.prod(points[:-1]))
    rows, line = points[0] * points[1], total // (points[0] * points[1])
    sizes = [depth, height, width]
    padded = volume
    for axis in (2, 3, 4):
        shape = [1, channels, *sizes]
        shape[axis] = 1
        zeros = w.constant(np.zeros(shape))
        padded = w.add("Concat", zeros, padded, zeros, axis=axis)
        sizes[axis - 2] += 2
    deep, high, wide = sizes
    picture = w.reshape(padded, [1, channels, deep * high, wide])

    flat = w.reshape(grid, [1, rows, line, 3])
    x, y, z = [
        w.add(
            "Slice",
            flat,
            w.constant([i], np.int64),
            w.constant([i + 1], np.int64),
            w.constant([3], np.int64),
        )
        for i in range(3)
    ]

    def position(value: str, count: int) -> str:
        """Index in the padded slices: 0 is the border, 1 the first real value."""
        half = w.add("Mul", value, w.constant(count / 2))
        index = w.add("Add", half, w.constant((count - 1) / 2 + 1))
        return w.add("Clip", index, w.constant(0.0), w.constant(float(count + 1)))

    x, y, z = position(x, width), position(y, height), position(z, depth)
    # CoreML has no Floor here. On a whole number this gives the slice before it with a
    # weight of 1 for the next one: the same result.
    before = w.add("Round", w.add("Sub", z, w.constant(0.5)))
    before = w.add("Clip", before, w.constant(0.0), w.constant(float(deep - 2)))
    weight = w.add("Sub", z, before)
    across = w.add("Mul", x, w.constant(2 / (wide - 1)))
    across = w.add("Sub", across, w.constant(1.0))
    samples = []
    for offset in (0, 1):
        first = w.add("Add", before, w.constant(float(offset)))
        row = w.add("Add", w.add("Mul", first, w.constant(float(high))), y)
        down = w.add("Mul", row, w.constant(2 / (deep * high - 1)))
        down = w.add("Sub", down, w.constant(1.0))
        place = w.add("Concat", across, down, axis=3)
        samples.append(
            w.add(
                "GridSample",
                picture,
                place,
                mode="linear",
                padding_mode="zeros",
                align_corners=1,
            )
        )
    weight = w.reshape(weight, [1, 1, rows, line])
    change = w.add("Mul", w.add("Sub", samples[1], samples[0]), weight)
    mixed = w.add("Add", samples[0], change)
    if points[0] == 1:
        w.reshape(mixed, [1, channels, *points[1:4]], output)
        return
    mixed = w.reshape(mixed, [channels, points[0], *points[1:4]])
    w.add("Transpose", mixed, output=output, perm=[1, 0, 2, 3, 4])


class _Slices:
    """Volumes 1 x C x D x H x W handled as a batch of D pictures: D x C x H x W."""

    OPS = (
        "Add",
        "AveragePool",
        "BatchNormalization",
        "Concat",
        "Conv",
        "LeakyRelu",
        "Relu",
        "Resize",
        "Softmax",
    )

    def __init__(self, writer: _Writer) -> None:
        self.w = writer
        self.known: dict[str, str] = {}
        self.whole: set[str] = set()

    def of(self, name: str) -> str:
        if name not in self.known:
            volume = self.w.reshape(name, self.w.shapes[name][1:])
            self.known[name] = self.w.add("Transpose", volume, perm=[1, 0, 2, 3])
        return self.known[name]

    def restore(self, name: str) -> None:
        """Writes the volume itself, for a node that needs it."""
        if name in self.known and name in self.whole:
            self.whole.discard(name)
            volume = self.w.add("Transpose", self.known[name], perm=[1, 0, 2, 3])
            self.w.reshape(volume, self.w.shapes[name], name)

    def convert(self, node: Any, attributes: dict[str, Any]) -> bool:
        w, result = self.w, node.output[0]
        shape = w.shapes[result]
        if node.op_type not in self.OPS or len(shape) != 5 or shape[0] != 1:
            return False
        if node.op_type in ("Concat", "Softmax") and attributes["axis"] != 1:
            return False
        if node.op_type == "Add" and any(w.shapes[i] != shape for i in node.input):
            return False
        name = f"{result}_slices"
        if node.op_type == "Concat":
            w.add("Concat", *[self.of(i) for i in node.input], output=name, axis=1)
        elif node.op_type == "Add":
            w.add("Add", *[self.of(i) for i in node.input], output=name)
        elif node.op_type == "BatchNormalization":
            inputs = [self.of(node.input[0]), *node.input[1:]]
            w.add("BatchNormalization", *inputs, output=name, **attributes)
        elif node.op_type == "Conv":
            self.convolution(node, attributes, name)
        else:
            value = self.of(node.input[0])
            _, _, _, high, wide = w.shapes[node.input[0]]
            if node.op_type == "Resize":
                scales = [1.0, 1.0, shape[3] / high, shape[4] / wide]
                w.add(
                    "Resize",
                    value,
                    "",
                    w.constant(scales),
                    output=name,
                    mode="nearest",
                    nearest_mode="floor",
                    coordinate_transformation_mode="asymmetric",
                )
            elif node.op_type == "AveragePool":
                w.add(
                    "AveragePool",
                    value,
                    output=name,
                    kernel_shape=[2, 2],
                    strides=[2, 2],
                    pads=[0, 0, 0, 0],
                )
            else:
                w.add(node.op_type, value, output=name, **attributes)
        self.known[result] = name
        self.whole.add(result)
        return True

    def convolution(self, node: Any, attributes: dict[str, Any], name: str) -> None:
        """One 2D convolution that reads each slice and its neighbours as channels."""
        w = self.w
        weight = w.value(node.input[1])
        after, before, deep, high, wide = weight.shape
        _, channels, depth, rows, columns = w.shapes[node.input[0]]
        if attributes["pads"] != [i // 2 for i in (deep, high, wide)] * 2:
            raise RuntimeError("Unexpected warping file: 3D convolution.")
        value = self.of(node.input[0])
        settings = {"kernel_shape": [high, wide], "pads": [high // 2, wide // 2] * 2}
        if deep == 1:
            flat = w.constant(weight[:, :, 0])
            w.add("Conv", value, flat, node.input[2], output=name, **settings)
            return
        zeros = w.constant(np.zeros((deep // 2, channels, rows, columns)))
        padded = w.add("Concat", zeros, value, zeros, axis=0)
        neighbours = [
            w.add(
                "Slice",
                padded,
                w.constant([i], np.int64),
                w.constant([i + depth], np.int64),
                w.constant([0], np.int64),
            )
            for i in range(deep)
        ]
        if high <= 3:
            flat = weight.transpose(0, 2, 1, 3, 4)
            flat = w.constant(flat.reshape(after, deep * before, high, wide))
            value = w.add("Concat", *neighbours, axis=1)
            w.add("Conv", value, flat, node.input[2], output=name, **settings)
            return
        # One convolution per neighbour: the GPU gives wrong values (23 % off on an M4)
        # for a 7x7 one that reads the thousand channels of all of them at once. The
        # option AllowLowPrecisionAccumulationOnGPU changes nothing to that.
        total = ""
        for i, neighbour in enumerate(neighbours):
            bias = [] if i else [node.input[2]]
            flat = w.constant(weight[:, :, i])
            part = w.add("Conv", neighbour, flat, *bias, **settings)
            if not total:
                total = part
            else:
                last = name if i == deep - 1 else ""
                total = w.add("Add", total, part, output=last)


def warping_module(path: str) -> Any:
    """The warping of PerformRecast and LivePortrait, for one face."""
    model = _simplified(path, {"batch": 1})
    w = _Writer(model)
    producers = {name: node for node in w.graph.node for name in node.output}
    nodes = list(w.graph.node)
    slices = _Slices(w)
    short: dict[str, str] = {}  # value of 6 dimensions -> the same without the first

    def rank(name: str) -> int:
        return len(w.shapes.get(name, []))

    def shortened(name: str) -> str:
        if rank(name) < 6:
            return name
        if name not in short:  # a constant
            short[name] = w.constant(w.value(name)[0])
        return short[name]

    for node in nodes:
        op, attributes, result = node.op_type, _attributes(node), node.output[0]
        shape = w.shapes[result]
        if slices.convert(node, attributes):
            continue
        for name in node.input:
            slices.restore(name)
        if op == "GridSample":
            volume, grid = node.input
            size = w.shapes[volume]
            source = volume
            while size[0] > 1 and producers[source].op_type in (
                "Reshape",
                "Tile",
                "Unsqueeze",
            ):  # the same volume for every point of the face: no need for copies
                source = producers[source].input[0]
            if w.shapes[source] != [1, *size[1:]]:
                raise RuntimeError("Unexpected warping file: volumes to sample.")
            slices.restore(source)
            _sample_3d(w, source, w.shapes[source], grid, w.shapes[grid], result)
        elif op in ("Tile",) or len(shape) == 7:
            continue
        elif op == "Reshape" and rank(node.input[0]) == 7:
            continue
        elif op == "Exp":
            w.add("Pow", w.constant(np.e), node.input[0], output=result)
        elif max(rank(name) for name in [*node.input, result] if name) < 6:
            w.nodes.append(node)
        else:
            inputs = [shortened(name) for name in node.input]
            name = f"{result}_short"
            if op in ("Reshape", "Unsqueeze"):
                target = shape[1:] if len(shape) == 6 else shape
                w.reshape(inputs[0], target, name if len(shape) == 6 else result)
            elif op == "Pow" and w.value(node.input[1]) == 2:
                w.add("Mul", inputs[0], inputs[0], output=name)
            elif op in ("Add", "Sub", "Mul"):
                w.add(op, *inputs, output=name)
            elif op == "Concat":
                w.add(op, *inputs, output=name, axis=attributes["axis"] - 1)
            elif op == "Transpose":
                order = [i - 1 for i in attributes["perm"] if i]
                w.add(op, inputs[0], output=name, perm=order)
            elif op == "ReduceSum" and attributes.get("keepdims", 1) == 0:
                axis = int(w.value(node.input[1]).item()) % 6 - 1
                axes = w.constant([axis], np.int64)
                total = w.add(op, inputs[0], axes, keepdims=0)
                w.reshape(total, shape, result)
            else:
                raise RuntimeError(f"Unexpected warping file: {op} in 6 dimensions.")
            if len(shape) == 6:
                short[result] = name
    w.finish()
    return model


def different_names(graph: Any) -> None:
    """Renames the values that CoreML would call the same.

    It writes every special character as "_". ONNX Runtime then tells such values apart,
    but no longer finds them when it reads the prepared model again at the next launch.
    """
    kept = {value.name for value in (*graph.input, *graph.output)}
    kept |= {weight.name for weight in graph.initializer}
    taken = {re.sub(r"\W", "_", name) for name in kept}
    renamed: dict[str, str] = {}
    for node in graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = renamed.get(name, name)
        for index, name in enumerate(node.output):
            if not name or name in kept:
                continue
            simple = re.sub(r"\W", "_", name)
            if simple in taken:
                renamed[name] = simple = f"coreml_name_{len(renamed)}"
                node.output[index] = simple
            taken.add(simple)


def quick_to_load(path: str) -> Any:
    """The same model without Gemm, for a file whose weights are in another file.

    Every weight that does not change stays in that other file.
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    weights = {weight.name: weight for weight in graph.initializer}
    products = {n.output[0] for n in graph.node if n.op_type == "MatMul"}
    nodes: list[Any] = []

    def changed(name: str, change: Any) -> str:
        value = numpy_helper.to_array(weights[name], base_dir=os.path.dirname(path))
        value = np.ascontiguousarray(change(value))
        graph.initializer.append(numpy_helper.from_array(value, f"{name}_changed"))
        return f"{name}_changed"

    for node in graph.node:
        inputs, result = list(node.input), node.output[0]
        if node.op_type == "Gemm":
            if (
                _attributes(node) != {"alpha": 1.0, "beta": 1.0, "transB": 1}
                or len(inputs) != 3
                or not weights.keys() >= {inputs[1], inputs[2]}
            ):
                raise RuntimeError("Unexpected file: Gemm.")
            product, bias = f"{result}_product", inputs[2]
            matrix = changed(inputs[1], np.transpose)
            nodes.append(helper.make_node("MatMul", [inputs[0], matrix], [product]))
        elif node.op_type == "Add" and any(
            a in weights and b in products for a, b in (inputs, inputs[::-1])
        ):
            bias, product = inputs if inputs[0] in weights else inputs[::-1]
        else:
            nodes.append(node)
            continue
        # An Add here would be joined to the MatMul as a Gemm when the model is loaded.
        bias = changed(bias, np.negative)
        nodes.append(helper.make_node("Sub", [product, bias], [result]))
    if len(nodes) == len(graph.node):
        raise RuntimeError("Unexpected file: nothing to replace.")
    used = {name for node in nodes for name in node.input}
    kept = [weight for weight in graph.initializer if weight.name in used]
    del graph.node[:], graph.initializer[:]
    graph.node.extend(nodes)
    graph.initializer.extend(kept)
    different_names(graph)
    return model


def _pad(w: _Writer, node: Any, attributes: dict[str, Any], shape: list[int]) -> bool:
    """Writes the borders as slices of the picture joined to it (few pixels only)."""
    mode = attributes.get("mode", b"constant")
    sizes = w.constants.get(node.input[1]) if len(node.input) > 1 else None
    if (
        mode not in (b"reflect", b"edge")
        or sizes is None
        or len(node.input) > 3
        or not shape
        or not all(shape)
    ):
        return False
    sizes = [int(size) for size in w.value(node.input[1])]
    before, after = sizes[: len(shape)], sizes[len(shape) :]
    if min(sizes) < 0 or max(sizes) > 4:
        return False
    axes = [axis for axis in range(len(shape)) if before[axis] or after[axis]]
    if not axes:
        return False
    value = node.input[0]

    def line(axis: int, position: int) -> str:
        return w.add(
            "Slice",
            value,
            w.constant([position], np.int64),
            w.constant([position + 1], np.int64),
            w.constant([axis], np.int64),
        )

    for axis in axes:
        last, mirror = shape[axis] - 1, mode == b"reflect"
        parts = [line(axis, k if mirror else 0) for k in range(before[axis], 0, -1)]
        parts.append(value)
        parts += [
            line(axis, last - k if mirror else last) for k in range(1, after[axis] + 1)
        ]
        value = w.add(
            "Concat",
            *parts,
            axis=axis,
            output=node.output[0] if axis == axes[-1] else "",
        )
    return True


def common_operations(path: str, fixed: dict[str, int]) -> Any:
    """Replaces the operations that make a model slow to load or that CoreML refuses.

    ONNX Runtime writes the weights of a Gemm as text for CoreML, and those of a MatMul
    in a file that loads at once.
    """
    from onnx import helper

    model = _simplified(path, fixed)
    w = _Writer(model)
    slices = _Slices(w)
    volumes = any(
        node.op_type == "Conv" and len(w.shapes.get(node.input[1], [])) == 5
        for node in w.graph.node
    )
    done = 0
    for node in list(w.graph.node):
        attributes, result = _attributes(node), node.output[0]
        if volumes and slices.convert(node, attributes):
            done += 1
            continue
        for name in node.input:
            slices.restore(name)
        shape = w.shapes.get(node.input[0], []) if node.input else []
        other = w.constants.get(node.input[1]) if len(node.input) > 1 else None
        if (
            node.op_type == "Gemm"
            and other is not None
            and len(shape) == 2
            and attributes.get("alpha", 1.0) == attributes.get("beta", 1.0) == 1.0
            and not attributes.get("transA", 0)
            and all(w.shapes.get(name) for name in node.input)
            and len(w.shapes[node.input[-1]]) == (1 if len(node.input) == 3 else 2)
        ):
            matrix = w.value(node.input[1])
            if attributes.get("transB", 0):
                matrix = matrix.T
            # An Add here would be joined again to the MatMul when the model is loaded.
            output = "" if len(node.input) == 3 else result
            weight = w.constant(matrix, matrix.dtype)
            value = w.add("MatMul", node.input[0], weight, output=output)
            if len(node.input) == 3:
                bias = w.constant(-w.value(node.input[2]), matrix.dtype)
                w.add("Sub", value, bias, output=result)
        elif node.op_type == "ReduceL2" and (other is not None or "axes" in attributes):
            axes = attributes.get("axes")
            axes = w.value(node.input[1]) if axes is None else axes
            square = w.add("Mul", node.input[0], node.input[0])
            keep = attributes.get("keepdims", 1)
            if w.opset >= 13:
                axes = w.constant(axes, np.int64)
                total = w.add("ReduceSum", square, axes, keepdims=keep)
            else:
                axes = [int(axis) for axis in axes]
                total = w.add("ReduceSum", square, axes=axes, keepdims=keep)
            w.add("Sqrt", total, output=result)
        elif (
            node.op_type == "Gather"
            and other is not None
            and not other.dims
            and result in w.shapes
            and all(shape)
        ):
            axis = attributes.get("axis", 0) % len(shape)
            index = int(w.value(node.input[1])) % shape[axis]
            part = w.add(
                "Slice",
                node.input[0],
                w.constant([index], np.int64),
                w.constant([index + 1], np.int64),
                w.constant([axis], np.int64),
            )
            w.reshape(part, w.shapes[result], result)
        elif node.op_type == "Pad" and _pad(w, node, attributes, shape):
            pass
        elif (
            node.op_type in ("Conv", "ConvTranspose", "AveragePool", "MaxPool")
            and "pads" not in attributes
            and attributes.get("auto_pad", b"NOTSET") in (b"NOTSET", b"VALID")
            and len(shape) > 2
        ):
            # CoreML refuses the whole model when the default padding is left out.
            pads = [0] * (2 * (len(shape) - 2))
            node.attribute.append(helper.make_attribute("pads", pads))
            w.nodes.append(node)
        else:
            w.nodes.append(node)
            continue
        done += 1
    if not done:
        raise RuntimeError("Unexpected file: nothing to replace.")
    for value in w.graph.output:
        slices.restore(value.name)
    w.finish()
    return model
