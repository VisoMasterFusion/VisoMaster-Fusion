import torch
import onnxruntime
import numpy as np

from app.processors.utils import faceutil
from app.processors.utils import platform_support

onnxruntime.set_default_logger_severity(4)
onnxruntime.log_verbosity_level = -1


def _load_model_bytes_with_shape_inference(model_path: str) -> bytes:
    """Load an ONNX model and run shape inference so TensorRT can partition the graph.

    DFM models exported by MVE PyTorch Trainer (and similar tools) often lack
    intermediate tensor shape annotations.  TensorRT's execution provider
    requires those annotations and raises a RuntimeException if they are absent.
    Running onnx.shape_inference.infer_shapes() fills them in without modifying
    the original file on disk.
    """
    try:
        import onnx
        from onnx import shape_inference as onnx_shape_inference

        model_proto = onnx.load(str(model_path))
        model_proto = onnx_shape_inference.infer_shapes(model_proto)
        return model_proto.SerializeToString()
    except Exception:
        # If onnx is unavailable or shape inference fails, fall back to the raw file.
        with open(str(model_path), "rb") as f:
            return f.read()


class DFMModel:
    def __init__(
        self,
        model_path: str,
        providers,
        device="cuda",
        gpu_id=0,
        function_worker=None,
    ):
        self._model_path = model_path
        self.providers = providers
        self.device = device
        self.device_type = device.split(":")[0]
        self.gpu_id = gpu_id
        self._function_worker = function_worker
        self.syncvec = torch.empty((1, 1), dtype=torch.float32, device=device)

        # Run ONNX shape inference before session creation so TensorRT can
        # partition the graph.  Models without shape annotations (e.g. those
        # exported by MVE PyTorch Trainer) would otherwise raise:
        #   "TensorRT input: … has no shape specified. Please run shape inference first."
        model_bytes = _load_model_bytes_with_shape_inference(model_path)

        def _make_session_options(provider_list):
            sess_opts = onnxruntime.SessionOptions()
            sess_opts.log_severity_level = 3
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

        # D-05: wrap session creation with descriptive error context.
        # If TensorRT still fails (e.g. unsupported ops), retry without it.
        try:
            sess = self._sess = onnxruntime.InferenceSession(
                model_bytes,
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
            else:
                raise RuntimeError(f"Failed to load DFM model: {e}") from e
        inputs = sess.get_inputs()

        if len(inputs) == 0 or "in_face" not in inputs[0].name:
            raise ValueError(f"Invalid model {model_path}")

        self._input_height, self._input_width = inputs[0].shape[1:3]
        self._model_type = 1

        if len(inputs) == 2:
            if "morph_value" not in inputs[1].name:
                raise ValueError(f"Invalid model {model_path}")
            self._model_type = 2

        elif len(inputs) > 2:
            raise ValueError(f"Invalid model {model_path}")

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        img    torch.Tensor  CHW uint8,float32
        morph_factor   float   used if model supports it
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

        io_binding = self._sess.io_binding()

        # Bind input image tensor
        io_binding.bind_input(
            name="in_face:0",
            device_type=self.device_type,
            device_id=self.binding_device_id,
            element_type=np.float32,
            shape=img.shape,
            buffer_ptr=img.data_ptr(),
        )

        # Bind morph factor if the model supports it
        if self._model_type == 2:
            morph_factor_t = torch.tensor(
                [morph_factor], dtype=torch.float32, device=self.device
            )
            io_binding.bind_input(
                name="morph_value:0",
                device_type=self.device_type,
                device_id=self.binding_device_id,
                element_type=np.float32,
                shape=morph_factor_t.shape,
                buffer_ptr=morph_factor_t.data_ptr(),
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
