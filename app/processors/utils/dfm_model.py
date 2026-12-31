import os
import re
from collections.abc import Mapping
from typing import Any

import torch
import onnxruntime
import numpy as np

from app.processors.utils import faceutil
from app.processors.utils import platform_support
from app.processors.utils import trt_rtx
from app.processors.utils.trt_rtx_repairs import mostly_fp16, to_fp32

onnxruntime.set_default_logger_severity(4)
onnxruntime.log_verbosity_level = -1


def _fix_amp_mixing(model: Any) -> bool:
    """Gives fixed sizes to the mixing step of an AMP model. True if it was changed.

    The morph value cuts two tensors along their channels and glues the pieces: the
    size of the pieces changes with the value. TensorRT cannot build an engine for the
    new sizes, and TensorRT RTX can crash the process. A choice between the same two
    tensors, channel by channel, gives the same numbers.
    """
    from onnx import helper, numpy_helper

    graph = model.graph
    morph = next((i.name for i in graph.input if "morph_value" in i.name), None)
    if morph is None:
        return False
    made_by = {output: node for node in graph.node for output in node.output}
    constants = {tensor.name: tensor for tensor in graph.initializer}
    for node in graph.node:  # PyTorch writes them as nodes
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            constants[node.output[0]] = node.attribute[0].t
    from_morph = {morph}
    for node in graph.node:
        if from_morph.intersection(node.input):
            from_morph.update(node.output)

    def is_cut(name: str) -> bool:
        node = made_by.get(name)
        return (
            node is not None
            and node.op_type == "Slice"
            and node.input[0] not in from_morph
            and bool(from_morph.intersection(node.input[1:]))
        )

    glued = [
        node
        for node in graph.node
        if node.op_type == "Concat"
        and len(node.input) == 2
        and all(map(is_cut, node.input))
        and any(a.name == "axis" and a.i == 1 for a in node.attribute)
    ]
    # Number of channels kept from the first tensor: int(channels * morph value)
    counts = [
        (node.output[0], int(numpy_helper.to_array(constants[size])))
        for node in graph.node
        if node.op_type == "Cast" and node.input[0] in from_morph
        for product in [made_by.get(node.input[0])]
        if product is not None and product.op_type == "Mul"
        for size in product.input
        if size in constants and numpy_helper.to_array(constants[size]).size == 1
    ]
    if len(glued) != 1 or len(counts) != 1:
        return False
    (concat,), ((count, channels),) = glued, counts
    first, second = (made_by[name].input[0] for name in concat.input)
    kind = next(a.i for a in made_by[count].attribute if a.name == "to")
    numbers = np.arange(channels, dtype=helper.tensor_dtype_to_np_dtype(kind))
    numbers = numbers.reshape(1, channels, 1, 1)
    graph.initializer.append(numpy_helper.from_array(numbers, "vmf_channels"))
    position = list(graph.node).index(concat)
    choice = [
        helper.make_node("Less", ["vmf_channels", count], ["vmf_first"]),
        helper.make_node("Where", ["vmf_first", first, second], list(concat.output)),
    ]
    graph.node.remove(concat)
    for node in reversed(choice):
        graph.node.insert(position, node)
    # The cuts, and what computed their sizes, are not read any more.
    while True:
        used = {name for node in graph.node for name in node.input}
        used.update(output.name for output in graph.output)
        unused = [node for node in graph.node if not used.intersection(node.output)]
        if not unused:
            return True
        for node in unused:
            graph.node.remove(node)


# Other settings some recent models have, with the value that changes nothing: it is
# used when the author of the model did not write a better one in the file
_SETTINGS = {"latent_sharpen": 0.0, "projection_sharpen": 0.0, "style_guidance": 1.0}
_AUTHOR = "author_"


def _free_settings(model: Any) -> bool:
    """Makes real inputs of the settings that have a value in the file.

    TensorRT would keep this value for good. It is noted in the properties of the model.
    """
    from onnx import numpy_helper

    graph, found = model.graph, False
    for value in list(graph.initializer):
        name = value.name.split(":")[0]
        if name in _SETTINGS and value.name in {i.name for i in graph.input}:
            number = float(numpy_helper.to_array(value).ravel()[0])
            model.metadata_props.add(key=_AUTHOR + name, value=str(number))
            graph.initializer.remove(value)
            found = True
    return found


def _load_model_file(model_path: str, one_picture: bool) -> tuple[bytes, bool]:
    """Returns the model made ready for TensorRT, and whether its graph was changed.

    DFM models exported by MVE PyTorch Trainer (and similar tools) often lack the shape
    of the intermediate tensors, which TensorRT requires. ``one_picture`` also fixes the
    number of pictures, for TensorRT RTX. The file on disk is not modified. The weights
    that are in files of their own stay there: they can be too big for one file.
    """
    try:
        import onnx

        model = onnx.load(str(model_path), load_external_data=False)
        changed = _fix_amp_mixing(model)
        if changed:
            del model.graph.value_info[:]  # The old sizes of the mixing step
        changed = _free_settings(model) or changed
        if one_picture:
            if mostly_fp16(model):  # FP16 gives wrong pictures with these models
                for value in (*model.graph.input, *model.graph.output):
                    if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
                        value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
                model = to_fp32(model)
            for value in (*model.graph.input, *model.graph.output):
                size = value.type.tensor_type.shape.dim[:1]
                if size and size[0].dim_value < 1:
                    size[0].dim_value = 1
        model = onnx.shape_inference.infer_shapes(model)
        return model.SerializeToString(), changed
    except Exception as error:
        print(f"[WARN] DFM model used as it is, it could not be prepared: {error}")
        with open(str(model_path), "rb") as f:
            return f.read(), False


def _weights_folder(content: bytes, model_path: str) -> tuple[str, bool]:
    """Folder of the weights of a "split" model, "" when the file holds them all.

    Also tells whether they are in FP16.
    """
    try:
        import onnx

        model = onnx.load_from_string(content)
        apart = onnx.TensorProto.EXTERNAL
        if any(weight.data_location == apart for weight in model.graph.initializer):
            return os.path.dirname(os.path.abspath(model_path)), mostly_fp16(model)
    except Exception:
        pass
    return "", False


def _size_from_name(model_path: str) -> int:
    """Resolution of a model whose file does not tell it, such as ``Name 320.dfm``."""
    sizes = re.findall(r"(?<!\d)(\d{3})(?!\d)", os.path.basename(model_path))
    return next((int(size) for size in sizes if int(size) % 16 == 0), 256)


class DFMModel:
    def __init__(
        self,
        model_path: str,
        providers,
        device="cuda",
        gpu_id=0,
        function_worker=None,
        use_rtx=False,
        coreml_prepare=None,
    ):
        self._model_path = model_path
        self.providers = providers
        self.device = device
        self.device_type = device.split(":")[0]
        self.gpu_id = gpu_id
        self._function_worker = function_worker
        self.syncvec = torch.empty((1, 1), dtype=torch.float32, device=device)

        model_bytes, changed = _load_model_file(model_path, one_picture=use_rtx)
        if changed:
            # Do not take the engine built for the original graph.
            self.providers = providers = [
                (p[0], {**p[1], "trt_engine_cache_prefix": f"{prefix}_fixed"})
                if isinstance(p, (list, tuple))
                and (prefix := p[1].get("trt_engine_cache_prefix"))
                else p
                for p in providers
            ]

        weights_folder, fp16_apart = _weights_folder(model_bytes, model_path)
        if fp16_apart and use_rtx:
            use_rtx = False  # They stay in FP16, wrong with TensorRT RTX
            print("[WARN] This DFM keeps FP16 weights in other files; using CUDA.")

        session_source: str | bytes = model_bytes
        if coreml_prepare is not None and not weights_folder and not changed:
            prepared_path, coreml_providers = coreml_prepare(str(model_path))
            self.providers = providers = coreml_providers
            if prepared_path != str(model_path):
                session_source = prepared_path

        def _make_session_options(provider_list, sess_opts=None):
            sess_opts = sess_opts or onnxruntime.SessionOptions()
            sess_opts.log_severity_level = 3
            if weights_folder:
                sess_opts.add_session_config_entry(
                    "session.model_external_initializers_file_folder_path",
                    weights_folder,
                )
            sess_opts.inter_op_num_threads = 1
            try:
                sess_opts.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
            except Exception:
                pass
            provider_names = {
                (p[0] if isinstance(p, (list, tuple)) else p)
                for p in (provider_list or ())
            }
            if provider_names & {
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CoreMLExecutionProvider",
            }:
                sess_opts.intra_op_num_threads = 1
                for cfg_key in (
                    "session.intra_op.allow_spinning",
                    "session.inter_op.allow_spinning",
                ):
                    try:
                        sess_opts.add_session_config_entry(cfg_key, "0")
                    except Exception:
                        pass
            if "CUDAExecutionProvider" in provider_names:
                try:
                    sess_opts.add_session_config_entry(
                        "session.use_device_allocator_for_initializers", "1"
                    )
                except Exception:
                    pass
            return sess_opts

        sess = None
        if use_rtx:
            # With CUDA behind it: the classic TensorRT provider is not used at all.
            self.providers = providers = [
                p
                for p in providers
                if (p[0] if isinstance(p, (list, tuple)) else p)
                != "TensorrtExecutionProvider"
            ]
            cuda_options = next(
                (
                    p[1]
                    for p in providers
                    if isinstance(p, (list, tuple)) and p[0] == "CUDAExecutionProvider"
                ),
                {"device_id": gpu_id},
            )
            try:
                sess = trt_rtx.create_session(
                    f"dfm_{os.path.splitext(os.path.basename(model_path))[0]}",
                    model_bytes,
                    gpu_id,
                    lambda options: _make_session_options(providers, options),
                    cuda_options,
                )
            except Exception as e:
                print(f"[WARN] TensorRT RTX could not load this DFM; using CUDA: {e}")

        # D-05: wrap session creation with descriptive error context.
        # If TensorRT or CoreML still fails (e.g. unsupported ops), retry without it.
        has_coreml_provider = any(
            (p[0] if isinstance(p, (list, tuple)) else p) == "CoreMLExecutionProvider"
            for p in (self.providers or ())
        )
        try:
            sess = self._sess = sess or onnxruntime.InferenceSession(
                session_source,
                sess_options=_make_session_options(self.providers),
                providers=self.providers,
            )
        except Exception as e:
            trt_error = "TensorRT" in str(e) or "tensorrt" in str(e).lower()
            if trt_error:
                # Strip TensorRT from the provider list and retry on CUDA/CPU.
                fallback_providers = [
                    p
                    for p in self.providers
                    if (p[0] if isinstance(p, (list, tuple)) else p)
                    != "TensorrtExecutionProvider"
                ]
                print(
                    f"[WARN] DFM model TensorRT load failed ({e}); retrying without TensorRT."
                )
                try:
                    sess = self._sess = onnxruntime.InferenceSession(
                        model_bytes,
                        sess_options=_make_session_options(fallback_providers),
                        providers=fallback_providers,
                    )
                except Exception as e2:
                    raise RuntimeError(f"Failed to load DFM model: {e2}") from e2
            elif has_coreml_provider:
                # Retry with ORT_ENABLE_BASIC on CoreML, then fall back to CPU.
                print(
                    f"[WARN] DFM model CoreML load failed ({e}); retrying with fallback..."
                )
                basic_opts = _make_session_options(self.providers)
                basic_opts.graph_optimization_level = (
                    onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
                )
                try:
                    sess = self._sess = onnxruntime.InferenceSession(
                        session_source,
                        sess_options=basic_opts,
                        providers=self.providers,
                    )
                except Exception:
                    cpu_providers = ["CPUExecutionProvider"]
                    cpu_opts = _make_session_options(cpu_providers)
                    cpu_opts.graph_optimization_level = (
                        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
                    )
                    try:
                        sess = self._sess = onnxruntime.InferenceSession(
                            model_bytes,
                            sess_options=cpu_opts,
                            providers=cpu_providers,
                        )
                        self.providers = cpu_providers
                    except Exception as e2:
                        raise RuntimeError(f"Failed to load DFM model: {e2}") from e2
            else:
                raise RuntimeError(f"Failed to load DFM model: {e}") from e
        inputs = {name: i for i in sess.get_inputs() for name in [i.name.split(":")[0]]}
        self._face_input = inputs.pop("in_face", None)
        self._morph_input = inputs.pop("morph_value", None)
        self._setting_inputs = {
            name: inputs.pop(name) for name in _SETTINGS if name in inputs
        }
        if self._face_input is None or inputs:
            raise ValueError(
                f"This file is not a DFM model: {os.path.basename(model_path)}"
            )
        self._model_type = 1 if self._morph_input is None else 2

        # Some recent models go further than their own face, up to 200% for example, and
        # then count the morph value as a part of this maximum.
        self._morph_max, self._morph_unit = 1.0, 1.0
        about = sess.get_modelmeta().custom_metadata_map
        try:
            self._morph_max = max(float(about.get("morph_max", 1.0)), 1.0)
        except ValueError:
            pass
        if about.get("morph_convention") == "fraction_of_morph_max":
            self._morph_unit = self._morph_max
        self._setting_values = {
            name: float(about.get(_AUTHOR + name, _SETTINGS[name]))
            for name in self._setting_inputs
        }

        height, width = self._face_input.shape[1:3]
        if not (isinstance(height, int) and isinstance(width, int)):
            height = width = _size_from_name(model_path)
        self._input_height, self._input_width = height, width

        # Position of the mask of the target face, the new face and its mask
        names = [output.name.split(":")[0] for output in sess.get_outputs()]
        wanted = ["out_face_mask", "out_celeb_face", "out_celeb_face_mask"]
        if "out_face_mask" not in names:
            wanted[0] = "out_celeb_face_mask"  # Some models only return this one
        if set(wanted) <= set(names):
            self._output_order = [names.index(name) for name in wanted]
        elif len(names) >= 3:
            self._output_order = [0, 1, 2]
        else:
            raise ValueError(
                f"This file is not a DFM model: {os.path.basename(model_path)}"
            )

        # Mapping function from ONNX Runtime data types to PyTorch dtypes (you may need to adjust based on your actual usage)
        self.onnx_to_torch_dtype = {
            "tensor(float)": torch.float32,
            "tensor(float16)": torch.float16,
            "tensor(double)": torch.float64,
            "tensor(int32)": torch.int32,
            "tensor(int64)": torch.int64,
            # Add other necessary dtype mappings as needed
        }

        # Mapping function from ONNX Runtime data types to NumPy dtypes for binding
        self.onnx_to_numpy_dtype = {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(double)": np.float64,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
            # Add other necessary dtype mappings as needed
        }

    @property
    def binding_device_id(self) -> int:
        return self.gpu_id if self.device_type != "cpu" else 0

    def get_model_path(self) -> str:
        return self._model_path

    def get_input_res(self) -> tuple[int, int]:
        return self._input_width, self._input_height

    def has_morph_value(self) -> bool:
        return self._model_type == 2

    @torch.no_grad()
    def convert(
        self,
        img: torch.Tensor,
        morph_factor: float = 0.75,
        rct: bool = False,
        settings: Mapping[str, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        img    torch.Tensor  CHW uint8,float32
        morph_factor   float   used if model supports it, 1 is the face of the model
        settings   added to the values of latent_sharpen... chosen by the author of the
                   model, used if it has them
        returns:
         img        NHW3  same dtype as img
         celeb_mask NHW1  same dtype as img
         face_mask  NHW1  same dtype as img
        """
        dtype = img.dtype

        # Normalize img and transform to NCHW
        img = self.to_ufloat32(img)
        img = torch.unsqueeze(img, 0)  # Add batch dimension

        # Resize to the input shape
        img = torch.nn.functional.interpolate(
            img,
            size=(self._input_height, self._input_width),
            mode="bilinear",
            align_corners=False,
        )

        # Convert from RGB to BGR Format (assuming input is RGB)
        img = img[:, [2, 1, 0], :, :]  # Reverse the channel dimension (C)

        # Transform from NCHW to NHWC and ensure tensor lives on self.device before data_ptr()
        img = img.permute(0, 2, 3, 1)
        if img.device != torch.device(self.device):
            img = img.to(self.device, non_blocking=True)
        img = img.contiguous()

        _, H, W, _ = img.shape
        face_type = self._face_input.type
        model_input = img.to(self.onnx_to_torch_dtype[face_type])

        io_binding = self._sess.io_binding()

        # Bind input image tensor
        io_binding.bind_input(
            name=self._face_input.name,
            device_type=self.device_type,
            device_id=self.binding_device_id,
            element_type=self.onnx_to_numpy_dtype[face_type],
            shape=model_input.shape,
            buffer_ptr=model_input.data_ptr(),
        )

        # Bind the morph factor and the other settings the model supports
        values = []
        if self._morph_input is not None:
            morph = min(morph_factor, self._morph_max) / self._morph_unit
            values.append((self._morph_input, morph))
        for name, setting in self._setting_inputs.items():
            chosen = self._setting_values[name] + (settings or {}).get(name, 0.0)
            values.append((setting, max(chosen, 0.0)))
        bound = []  # Keeps the tensors until the end of the run
        for model_value, number in values:
            bound.append(
                torch.tensor(
                    [number],
                    dtype=self.onnx_to_torch_dtype[model_value.type],
                    device=self.device,
                )
            )
            io_binding.bind_input(
                name=model_value.name,
                device_type=self.device_type,
                device_id=self.binding_device_id,
                element_type=self.onnx_to_numpy_dtype[model_value.type],
                shape=bound[-1].shape,
                buffer_ptr=bound[-1].data_ptr(),
            )

        # Prepare output tensors and bind them
        outputs = self._sess.get_outputs()
        binding_outputs: list[torch.Tensor | None] = []
        has_dynamic_outputs = False

        for idx, output in enumerate(outputs):
            raw_shape = output.shape
            is_dynamic = any(
                not (
                    (isinstance(dim, int) and dim > 0)
                    or (isinstance(dim, str) and dim.isdigit() and int(dim) > 0)
                )
                for dim in raw_shape[1:]
            )
            if is_dynamic:
                # Issue #347: PyTorch DFL .dfm models often export symbolic/dynamic
                # output spatial dimensions; let ORT allocate the output buffer instead
                # of binding a (1, 1, 1, 1) placeholder that fails shape verification.
                has_dynamic_outputs = True
                binding_outputs.append(None)
                io_binding.bind_output(
                    name=output.name,
                    device_type=self.device_type,
                    device_id=self.binding_device_id,
                )
            else:
                # Convert shape to a valid tuple of integers
                shape = self.convert_shape(raw_shape)

                # Create a torch tensor with the shape and dtype of the output
                torch_dtype = self.onnx_to_torch_dtype[output.type]
                tensor_output = torch.empty(
                    shape, dtype=torch_dtype, device=self.device
                ).contiguous()

                # Append the tensor to the list
                binding_outputs.append(tensor_output)

                # Bind the output using ONNX Runtime's io_binding
                io_binding.bind_output(
                    name=output.name,
                    device_type=self.device_type,
                    device_id=self.binding_device_id,
                    element_type=self.onnx_to_numpy_dtype[
                        output.type
                    ],  # Use NumPy dtype for element_type
                    shape=shape,
                    buffer_ptr=tensor_output.data_ptr(),
                )

        fw = getattr(self, "_function_worker", None)
        if fw is not None:
            fw.run_ort_with_iobinding(self._sess, io_binding)
        else:
            if self.device_type == "cuda":
                platform_support.blocking_stream_sync(device=self.gpu_id)
            elif self.device_type != "cpu":
                self.syncvec.cpu()
            self._sess.run_with_iobinding(io_binding)

            # POST-INFERENCE SYNC: binding_outputs are pre-allocated PyTorch VRAM tensors
            # and ORT writes them asynchronously on its own stream. They are read directly
            # below, so without this we can consume half-written data.
            io_binding.synchronize_outputs()

        if has_dynamic_outputs:
            extracted_on_gpu = False
            if self.device_type == "cuda" and hasattr(io_binding, "get_outputs"):
                try:
                    ort_values = io_binding.get_outputs()
                    if len(ort_values) == len(binding_outputs) and all(
                        hasattr(ov, "to_dlpack") for ov in ort_values
                    ):
                        gpu_extracted: list[torch.Tensor | None] = list(binding_outputs)
                        for idx, existing in enumerate(gpu_extracted):
                            if existing is None:
                                # Clone out of ORT's ephemeral OrtValue buffer so deleting
                                # io_binding below cannot invalidate the returned tensor.
                                gpu_extracted[idx] = torch.from_dlpack(
                                    ort_values[idx].to_dlpack()
                                ).to(device=self.device, copy=True)
                        binding_outputs = gpu_extracted
                        extracted_on_gpu = True
                except Exception:
                    extracted_on_gpu = False
            if not extracted_on_gpu:
                ort_outputs_cpu = io_binding.copy_outputs_to_cpu()
                for idx, existing in enumerate(binding_outputs):
                    if existing is None:
                        binding_outputs[idx] = torch.from_numpy(
                            np.ascontiguousarray(ort_outputs_cpu[idx])
                        ).to(self.device)

        binding_outputs = [binding_outputs[i] for i in self._output_order]

        # Process outputs (resize, clip channels, and convert back to original dtype)
        out_face_mask = self.to_dtype(
            self.ch(self.resize(binding_outputs[0], (W, H)), 1), dtype
        )

        # NHWC to HWC
        out_face_mask = torch.squeeze(out_face_mask, dim=0)

        # Process outputs (resize, clip channels, and convert back to original dtype)
        out_celeb = self.to_dtype(
            self.ch(self.resize(binding_outputs[1], (W, H)), 3), dtype
        )

        # Process outputs (resize, clip channels, and convert back to original dtype)
        out_celeb_mask = self.to_dtype(
            self.ch(self.resize(binding_outputs[2], (W, H)), 1), dtype
        )

        # Clean up bound output containers immediately to release underlying VRAM buffers
        del binding_outputs
        del io_binding

        # If rct is enabled, further processing is needed
        if rct:
            # convert img back to original dtype
            img = self.to_dtype(img, dtype)
            # Convert BGR -> RGB before RCT (which expects RGB for rgb_to_lab)
            if out_celeb.shape[-1] == 3:
                out_celeb = out_celeb[..., [2, 1, 0]]
            if img.shape[-1] == 3:
                img = img[..., [2, 1, 0]]
            # apply rct
            out_celeb = self.rct(out_celeb, img, out_celeb_mask, out_celeb_mask, 0.3)
            # NHWC to HWC (already RGB)
            out_celeb = torch.squeeze(out_celeb, dim=0)
        else:
            # NHWC to HWC
            out_celeb = torch.squeeze(out_celeb, dim=0)
            if out_celeb.shape[-1] == 3:  # Check if there are 3 channels
                out_celeb = out_celeb[
                    ..., [2, 1, 0]
                ]  # Safe way to reorder channels from BGR to RGB

        # NHWC to HWC
        out_celeb_mask = torch.squeeze(out_celeb_mask, dim=0)

        return out_celeb, out_celeb_mask, out_face_mask

    @torch.no_grad()
    def rct(
        self,
        img: torch.Tensor,
        like: torch.Tensor,
        mask: torch.Tensor | None = None,
        like_mask: torch.Tensor | None = None,
        mask_cutoff: float = 0.5,
    ) -> torch.Tensor:
        """
        Transfer color using the RCT method.

        Args:
            img (torch.Tensor): [N, H, W, 3] torch.uint8/torch.float32
            like (torch.Tensor): [N, H, W, 3] torch.uint8/torch.float32
            mask (torch.Tensor, optional): [N, H, W, 1] torch.uint8/torch.float32
            like_mask (torch.Tensor, optional): [N, H, W, 1] torch.uint8/torch.float32
            mask_cutoff (float, optional): Cutoff value for masks. Defaults to 0.5.

        Returns:
            torch.Tensor: The color-transferred image. [N, C, H, W]
        """
        dtype = img.dtype
        N = img.shape[0]  # Batch size

        # Convert images to float32 and normalize to [0, 1]
        img = self.to_ufloat32(img).permute(0, 3, 1, 2)  # Convert to (N, 3, H, W)
        like_for_stat = self.to_ufloat32(like).permute(
            0, 3, 1, 2
        )  # Convert to (N, 3, H, W)

        # Convert to LAB color space for each image in the batch
        img_lab = torch.stack(
            [faceutil.rgb_to_lab(img[i], False) for i in range(N)]
        )  # Convert to LAB in (N, 3, H, W)
        like_lab = torch.stack(
            [faceutil.rgb_to_lab(like_for_stat[i], False) for i in range(N)]
        )  # Convert to LAB in (N, 3, H, W)

        # Prepare masks in (N, H, W) format without corrupting LAB pixels with zeros
        like_mask_nhw = (
            self.get_image(self.ch(self.to_ufloat32(like_mask), 1), "NHW")
            if like_mask is not None
            else None
        )
        img_mask_nhw = (
            self.get_image(self.ch(self.to_ufloat32(mask), 1), "NHW")
            if mask is not None
            else None
        )

        # Initialize the output tensor
        img_out = torch.zeros_like(img_lab)

        # Process each image in the batch
        for i in range(N):
            # Compute statistics strictly over valid pixels (guarding valid.sum() >= 2)
            if img_mask_nhw is not None:
                src_valid = img_mask_nhw[i] >= mask_cutoff
                src_pixels = (
                    img_lab[i][:, src_valid]
                    if int(src_valid.sum().item()) >= 2
                    else img_lab[i].reshape(3, -1)
                )
            else:
                src_pixels = img_lab[i].reshape(3, -1)

            if like_mask_nhw is not None:
                like_valid = like_mask_nhw[i] >= mask_cutoff
                like_pixels = (
                    like_lab[i][:, like_valid]
                    if int(like_valid.sum().item()) >= 2
                    else like_lab[i].reshape(3, -1)
                )
            else:
                like_pixels = like_lab[i].reshape(3, -1)

            source_l_mean, source_l_std = src_pixels[0].mean(), src_pixels[0].std()
            source_a_mean, source_a_std = src_pixels[1].mean(), src_pixels[1].std()
            source_b_mean, source_b_std = src_pixels[2].mean(), src_pixels[2].std()

            like_l_mean, like_l_std = like_pixels[0].mean(), like_pixels[0].std()
            like_a_mean, like_a_std = like_pixels[1].mean(), like_pixels[1].std()
            like_b_mean, like_b_std = like_pixels[2].mean(), like_pixels[2].std()

            # Perform color transfer adjustments in (3, H, W)
            source_l = img_lab[i, 0]
            source_a = img_lab[i, 1]
            source_b = img_lab[i, 2]

            # Adjust L, A, B channels
            source_l = (source_l - source_l_mean) * (
                like_l_std / (source_l_std + 1e-6)
            ) + like_l_mean
            source_a = (source_a - source_a_mean) * (
                like_a_std / (source_a_std + 1e-6)
            ) + like_a_mean
            source_b = (source_b - source_b_mean) * (
                like_b_std / (source_b_std + 1e-6)
            ) + like_b_mean

            # Clip the adjusted channels to valid LAB ranges
            source_l = torch.clamp(source_l, 0, 100)
            source_a = torch.clamp(source_a, -127, 127)
            source_b = torch.clamp(source_b, -127, 127)

            # Stack channels back together in (3, H, W)
            img_out[i] = torch.stack([source_l, source_a, source_b], dim=0)

        # Clean up intermediate tensors to free VRAM before final conversion
        del img_lab, like_lab

        # Convert back to RGB for each image in the batch
        img_out = torch.stack(
            [faceutil.lab_to_rgb(img_out[i], False) for i in range(N)]
        )  # Convert from LAB to RGB directly in (N, 3, H, W)

        # Convert back to the original data type
        img_out = self.to_dtype(img_out, dtype).permute(
            0, 2, 3, 1
        )  # Convert back to (N, H, W, 3)
        return img_out

    def convert_shape(self, shape: tuple | list) -> tuple[int, ...]:
        # Iterate over each dimension in the shape
        return tuple(
            int(dim)
            if isinstance(dim, int) or (isinstance(dim, str) and dim.isdigit())
            else 1
            for dim in shape
        )

    def to_dtype(self, img, dtype, from_tanh=False):
        if dtype == torch.float32:
            return self.to_ufloat32(img, from_tanh=from_tanh)
        elif dtype == torch.uint8:
            return self.to_uint8(img, from_tanh=from_tanh)
        else:
            raise ValueError("unsupported dtype")

    def to_ufloat32(self, img, as_tanh=False, from_tanh=False):
        """
        Convert to uniform float32
        """
        if img.dtype == torch.uint8:
            img = img.to(torch.float32)
            if as_tanh:
                img /= 127.5
                img -= 1.0
            else:
                img /= 255.0
        elif img.is_floating_point():
            img = img.to(torch.float32)
            if from_tanh:
                img = (img + 1.0) / 2.0

        return img

    def to_uint8(self, img, from_tanh=False):
        """
        Convert to uint8

        if current image dtype is floating point (fp16/bf16/fp32/fp64),
        promote to float32, scale by 255, round, and clamp to [0, 255].
        """
        if img.is_floating_point():
            img = img.to(torch.float32)
            if from_tanh:
                img = (img + 1.0) / 2.0

            img = (img * 255.0).round().clamp(0, 255)

        return img.to(torch.uint8)

    def get_image(self, img, tensor_format):
        """
        Returns a PyTorch tensor image with the desired format.

        Args:
            img (torch.Tensor): Input image tensor.
            format (str): Desired format, e.g., 'NHWC', 'HWCN', 'NHW'.

        Returns:
            torch.Tensor: The image tensor in the desired format.
        """
        tensor_format = tensor_format.upper()

        # First slice missing dims
        N_slice = 0 if "N" not in tensor_format else slice(None)
        H_slice = 0 if "H" not in tensor_format else slice(None)
        W_slice = 0 if "W" not in tensor_format else slice(None)
        C_slice = 0 if "C" not in tensor_format else slice(None)
        img = img[N_slice, H_slice, W_slice, C_slice]

        f = ""
        if "N" in tensor_format:
            f += "N"
        if "H" in tensor_format:
            f += "H"
        if "W" in tensor_format:
            f += "W"
        if "C" in tensor_format:
            f += "C"

        if f != tensor_format:
            # Transpose to target
            d = {s: i for i, s in enumerate(f)}
            transpose_order = [d[s] for s in tensor_format]
            img = img.permute(
                transpose_order
            )  # PyTorch uses permute for transpose-like operations

        return img.contiguous()  # Ensures that the tensor is contiguous in memory

    def ch(self, img, TC: int):
        """
        Clips or expands the channel dimension to the target number of channels.

        Args:
            img (torch.Tensor): Input image tensor with shape (N, H, W, C).
            TC (int): Target number of channels, must be >= 1.

        Returns:
            torch.Tensor: Image tensor with the target number of channels.
        """
        _, _, _, C = img.shape

        if TC <= 0:
            raise ValueError(f"channels must be positive value, not {TC}")

        if TC > C:
            # Channel expansion
            img = img[..., 0:1]  # Clip to single channel first.
            img = img.repeat(1, 1, 1, TC)  # Expand by repeat along the last dimension
        elif TC < C:
            # Channel reduction by clipping
            img = img[..., :TC]

        return img

    def resize(self, img: torch.Tensor, size: tuple, interpolation: str = "bilinear"):
        """
        Resize a PyTorch tensor image to the target size (W, H).

        Args:
            img (torch.Tensor): Input image tensor with shape (N, H, W, C).
            size (Tuple[int, int]): Target size as (width, height).
            interpolation (str): Interpolation method, can be 'nearest', 'bilinear', or 'bicubic'.

        Returns:
            torch.Tensor: Resized image tensor with shape (N, TH, TW, C).
        """
        # Ensure the interpolation method is supported
        supported_interpolations = {"nearest", "bilinear", "bicubic"}
        if interpolation not in supported_interpolations:
            raise ValueError(
                f"Interpolation '{interpolation}' not supported. Choose from {supported_interpolations}."
            )

        # Input image shape
        _, H, W, _ = img.shape
        TW, TH = size  # Target Width and Height

        if W != TW or H != TH:
            # PyTorch expects channel dimension to be the second (N, C, H, W) format
            img = img.permute(0, 3, 1, 2)  # Convert to (N, C, H, W)

            # Resize using torch.nn.functional.interpolate
            img = torch.nn.functional.interpolate(
                img, size=(TH, TW), mode=interpolation, align_corners=False
            )

            # Convert back to original shape (N, H, W, C)
            img = img.permute(0, 2, 3, 1)

        return img
