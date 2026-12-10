import math
from typing import TYPE_CHECKING, Any

import torch
import numpy as np
from torchvision.transforms import v2
from app.processors.utils import faceutil

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker


class FrameEnhancers:
    """
    Manages frame enhancement (upscaling, colorization) models and processes.

    This class handles model loading, tiling for large images, and execution
    of various ONNX models (RealESRGAN, BSRGan, Deoldify, DDColor, etc.).
    """

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ) -> None:
        """
        Initializes the FrameEnhancers class.

        Args:
            models_processor (ModelsProcessor): The central processor that manages
                                               model loading, unloading, and execution.
            function_worker (FunctionWorker): The central FunctionWorker instance. Passed to sub-processors
                                              so they can route calls through this Facade.
        """
        self.models_processor = models_processor
        self.function_worker = function_worker
        self.current_enhancer_model: str | None = (
            None  # Tracks the currently active enhancer model
        )
        self.model_map: dict[str, str] = {
            # Maps user-facing names to internal model keys (used in models_processor)
            "RealEsrgan-x2-Plus": "RealEsrganx2Plus",
            "RealEsrgan-x4-Plus": "RealEsrganx4Plus",
            "BSRGan-x2": "BSRGANx2",
            "BSRGan-x4": "BSRGANx4",
            "UltraSharp-x4": "UltraSharpx4",
            "UltraMix-x4": "UltraMixx4",
            "RealEsr-General-x4v3": "RealEsrx4v3",
            "DeOldify-Artistic": "DeoldifyArt",
            "DeOldify-Stable": "DeoldifyStable",
            "DeOldify-Video": "DeoldifyVideo",
            "DDColor-Artistic": "DDColorArt",
            "DDColor": "DDcolor",
        }

    def unload_models(self) -> None:
        """
        Unloads the currently active enhancer model to free up VRAM.
        This is thread-safe, using the model_lock from models_processor.
        """
        with self.models_processor.model_lock:
            if self.current_enhancer_model:
                self.models_processor.unload_model(self.current_enhancer_model)
                self.current_enhancer_model = None

    def _run_model_with_lazy_build_check(
        self, model_name: str, ort_session: Any, io_binding: Any
    ) -> None:
        """
        Runs the ONNX session with IOBinding, handling TensorRT lazy build dialogs.

        This centralizes the try/finally logic for showing/hiding the build progress
        dialog and includes the critical synchronization steps (Pre and Post inference)
        for CUDA or other devices.

        Args:
            model_name (str): The name of the model being run.
            ort_session: The ONNX Runtime session instance.
            io_binding: The pre-configured IOBinding object.
        """
        # Check if TensorRT is performing its one-time build for this model
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            # Show a "please wait" dialog to the user
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            self.function_worker.run_ort_with_iobinding(ort_session, io_binding)
        finally:
            # Always hide the dialog, even if the run fails
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    @torch.no_grad()
    def run_enhance_frame_tile_process(
        self,
        img: torch.Tensor,
        enhancer_type: str,
        tile_size: int = 256,
        scale: int = 1,
    ) -> torch.Tensor:
        """
        Applies a selected enhancement model to an image using a tiling process.
        This is necessary for high-resolution images that don't fit into
        VRAM in one go.

        Args:
            img (torch.Tensor): The input image tensor (B, C, H, W).
            enhancer_type (str): The name of the enhancer to use (e.g., "RealEsrgan-x4-Plus").
            tile_size (int): The size of the square tiles to process.
            scale (int): The upscaling factor of the model (e.g., 2 for x2, 4 for x4).

        Returns:
            torch.Tensor: The enhanced (upscaled or colorized) image tensor.
        """
        # Model loading/unloading is now handled by control_actions.py (UI events).
        # We remove the redundant per-frame logic to prevent conflicts.
        # The 'current_enhancer_model' state is still set by control_actions.

        _, _, height, width = img.shape

        # Select the upscaling function based on the enhancer_type
        upscaler_functions = {
            "RealEsrgan-x2-Plus": self.run_realesrganx2,
            "RealEsrgan-x4-Plus": self.run_realesrganx4,
            "BSRGan-x2": self.run_bsrganx2,
            "BSRGan-x4": self.run_bsrganx4,
            "UltraSharp-x4": self.run_ultrasharpx4,
            "UltraMix-x4": self.run_ultramixx4,
            "RealEsr-General-x4v3": self.run_realesrx4v3,
        }

        fn_upscaler = upscaler_functions.get(enhancer_type)
        if not fn_upscaler:
            return img

        # N-M09: Pre-check model load ONCE before tiling so a failed load does not
        # thrash disk/logs on every single tile.
        mp_models = getattr(self.models_processor, "models", None)
        mp_load = getattr(self.models_processor, "load_model", None)
        if isinstance(mp_models, dict) and callable(mp_load):
            internal_model_name = self.model_map.get(enhancer_type, enhancer_type)
            ort_session = mp_models.get(internal_model_name)
            if not ort_session:
                ort_session = mp_load(internal_model_name)
            if not ort_session:
                print(
                    f"[WARN] Model {internal_model_name} failed to load; falling back to bilinear resize."
                )
                return torch.nn.functional.interpolate(
                    img,
                    size=(height * scale, width * scale),
                    mode="bilinear",
                    align_corners=False,
                )

        # --- 1. Calculate Overlapping Tiling and Padding (N-M09) ---
        # Keep every tile fed to the model strictly (tile_size x tile_size) for
        # TensorRT static-shape compatibility while adding tile_pad context overlap
        # to eliminate 512px tile boundary seams.
        tile_pad = 16 if tile_size >= 64 else 0
        tile_step = max(1, tile_size - 2 * tile_pad)

        tiles_x = math.ceil(width / tile_step)
        tiles_y = math.ceil(height / tile_step)

        pad_left = tile_pad
        pad_top = tile_pad
        needed_w = (tiles_x - 1) * tile_step + tile_size
        needed_h = (tiles_y - 1) * tile_step + tile_size
        pad_right = max(0, needed_w - width - pad_left)
        pad_bottom = max(0, needed_h - height - pad_top)

        if pad_left or pad_right or pad_top or pad_bottom:
            img = torch.nn.functional.pad(
                img, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate"
            )

        # --- 2. Prepare Unpadded Output Tensor (MEM-07) ---
        b, c, _, _ = img.shape
        out_height = height * scale
        out_width = width * scale
        output = torch.empty(
            (b, c, out_height, out_width),
            dtype=torch.float32,
            device=self.models_processor.device,
        ).contiguous()

        # --- 3. Process Overlapping Tiles ---
        output_tile = torch.zeros(
            (b, c, tile_size * scale, tile_size * scale),
            dtype=torch.float32,
            device=self.models_processor.device,
        ).contiguous()

        crop_pad = tile_pad * scale
        crop_span = tile_step * scale

        for j in range(tiles_y):
            for i in range(tiles_x):
                x_in = i * tile_step
                y_in = j * tile_step

                # Extract the (tile_size x tile_size) input tile with tile_pad halo on all sides
                input_tile = img[
                    :, :, y_in : y_in + tile_size, x_in : x_in + tile_size
                ].contiguous()

                # Run the selected upscaler function into the pre-allocated tile
                fn_upscaler(input_tile, output_tile)
                del input_tile

                # --- 4. Reassemble Output (discard tile_pad halo, clip to unpadded bounds) ---
                output_y_start = j * crop_span
                output_x_start = i * crop_span
                valid_h = min(crop_span, out_height - output_y_start)
                valid_w = min(crop_span, out_width - output_x_start)
                if valid_h > 0 and valid_w > 0:
                    output[
                        :,
                        :,
                        output_y_start : output_y_start + valid_h,
                        output_x_start : output_x_start + valid_w,
                    ].copy_(
                        output_tile[
                            :,
                            :,
                            crop_pad : crop_pad + valid_h,
                            crop_pad : crop_pad + valid_w,
                        ]
                    )

        del output_tile
        return output

    @torch.no_grad()
    def _run_enhancer_model(
        self, model_name: str, image: torch.Tensor, output: torch.Tensor
    ) -> None:
        """
        Private helper to run any specified enhancer model.

        This function centralizes the logic for:
        1. Translating user-facing model names to internal keys via model_map.
        2. Lazy-loading the model.
        3. Handling model loading errors with a robust fallback.
        4. Setting up IOBinding for inputs and outputs.
        5. Calling the synchronized execution function.

        Args:
            model_name (str): Either a user-facing name (e.g., "RealEsrgan-x4-Plus") or
                              an internal key (e.g., "RealEsrganx4Plus"). model_map is
                              consulted first; if no mapping is found the name is used as-is.
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        # Translate user-facing name to internal model key if applicable
        model_name = self.model_map.get(model_name, model_name)

        # Lazy-load the model if it's not already in memory (never hold model_lock across load_model)
        ort_session = self.models_processor.models.get(model_name)
        if not ort_session:
            ort_session = self.models_processor.load_model(model_name)
        if ort_session:
            prev_model = None
            with self.models_processor.model_lock:
                if (
                    self.current_enhancer_model
                    and self.current_enhancer_model != model_name
                ):
                    prev_model = self.current_enhancer_model
                self.current_enhancer_model = model_name
            if prev_model:
                self.models_processor.unload_model(prev_model)

        if not ort_session:
            # This fix ensures the output tensor is correctly populated instead
            # of containing uninitialized data (garbage).
            print(f"[WARN] Model {model_name} not loaded, skipping enhancer.")

            if image.shape == output.shape:
                # For 1:1 models (like colorizers), just copy the input
                output.copy_(image)
            elif image.shape[1] != output.shape[1]:
                # Channel-count mismatch (e.g., 3-ch RGB input -> 2-ch AB output)
                output.zero_()
            else:
                # For upscalers, use bilinear interpolation as a fallback
                resized_image = torch.nn.functional.interpolate(
                    image, size=output.shape[-2:], mode="bilinear", align_corners=False
                )
                output.copy_(resized_image)
            return

        # Bind inputs and outputs directly to GPU memory pointers
        io_binding = ort_session.io_binding()

        input_name = ort_session.get_inputs()[0].name
        output_name = ort_session.get_outputs()[0].name

        # Bind input tensor
        io_binding.bind_input(
            name=input_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=image.size(),
            buffer_ptr=image.data_ptr(),
        )
        # Bind output tensor
        io_binding.bind_output(
            name=output_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=output.size(),
            buffer_ptr=output.data_ptr(),
        )

        # Run the model with lazy build handling and synchronization
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)

    def run_realesrganx2(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the RealEsrganx2Plus model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("RealEsrganx2Plus", image, output)

    def run_realesrganx4(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the RealEsrganx4Plus model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("RealEsrganx4Plus", image, output)

    def run_realesrx4v3(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the RealEsrx4v3 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("RealEsrx4v3", image, output)

    def run_bsrganx2(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the BSRGANx2 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("BSRGANx2", image, output)

    def run_bsrganx4(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the BSRGANx4 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("BSRGANx4", image, output)

    def run_ultrasharpx4(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the UltraSharpx4 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("UltraSharpx4", image, output)

    def run_ultramixx4(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the UltraMixx4 model on a given image tensor.
        This function is typically called per-tile by run_enhance_frame_tile_process.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("UltraMixx4", image, output)

    def run_deoldify_artistic(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the DeoldifyArt (artistic colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DeoldifyArt", image, output)

    def run_deoldify_stable(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the DeoldifyStable (stable colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DeoldifyStable", image, output)

    def run_deoldify_video(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the DeoldifyVideo (video colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DeoldifyVideo", image, output)

    def run_ddcolor_artistic(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the DDColorArt (artistic colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DDColorArt", image, output)

    def run_ddcolor(self, image: torch.Tensor, output: torch.Tensor) -> None:
        """
        Runs the DDcolor (general colorization) model on a given image tensor.

        Args:
            image (torch.Tensor): The input image (or tile) tensor.
            output (torch.Tensor): The pre-allocated output tensor to be filled.
        """
        self._run_enhancer_model("DDcolor", image, output)

    @torch.no_grad()
    def enhance_core(self, img: torch.Tensor, control: dict[str, Any]) -> torch.Tensor:
        enhancer_type = control["FrameEnhancerTypeSelection"]

        match enhancer_type:
            case (
                "RealEsrgan-x2-Plus"
                | "RealEsrgan-x4-Plus"
                | "BSRGan-x2"
                | "BSRGan-x4"
                | "UltraSharp-x4"
                | "UltraMix-x4"
                | "RealEsr-General-x4v3"
            ):
                tile_size = 512

                if (
                    enhancer_type == "RealEsrgan-x2-Plus"
                    or enhancer_type == "BSRGan-x2"
                ):
                    scale = 2
                else:
                    scale = 4

                alpha = float(control["FrameEnhancerBlendSlider"]) / 100.0
                if img.dtype == torch.uint8:
                    max_range = 255
                else:
                    max_range = 65535 if bool(torch.max(img) > 255) else 255

                if alpha <= 0.0:
                    t_scale = v2.Resize(
                        (img.shape[1] * scale, img.shape[2] * scale),
                        interpolation=v2.InterpolationMode.BILINEAR,
                        antialias=False,
                    )
                    out_f = t_scale(img).to(dtype=torch.float32)
                else:
                    image = img.to(dtype=torch.float32, copy=True)
                    image.div_(float(max_range))
                    image = torch.unsqueeze(image, 0).contiguous()

                    image = self.run_enhance_frame_tile_process(
                        image, enhancer_type, tile_size=tile_size, scale=scale
                    )

                    image = torch.squeeze(image, 0)
                    image.clamp_(0.0, 1.0).mul_(float(max_range))

                    if alpha >= 1.0:
                        out_f = image
                    else:
                        t_scale = v2.Resize(
                            (img.shape[1] * scale, img.shape[2] * scale),
                            interpolation=v2.InterpolationMode.BILINEAR,
                            antialias=False,
                        )
                        img_scaled = t_scale(img).to(dtype=torch.float32)
                        image.mul_(alpha).add_(img_scaled, alpha=1.0 - alpha)
                        del img_scaled
                        out_f = image

                out_f.clamp_(0.0, float(max_range))
                if max_range == 255:
                    img = out_f.to(torch.uint8)
                else:
                    img = out_f.to(torch.uint16)
                del out_f

            case "DeOldify-Artistic" | "DeOldify-Stable" | "DeOldify-Video":
                render_factor = 384  # 12 * 32 | highest quality = 20 * 32 == 640

                _, h, w = img.shape
                t_resize_i = v2.Resize(
                    (render_factor, render_factor),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )

                image = t_resize_i(img).type(torch.float32)

                # --- Need Black and White image ---
                r, g, b = image[0], image[1], image[2]
                gray = 0.299 * r + 0.587 * g + 0.114 * b
                image_bw = gray.unsqueeze(0).repeat(3, 1, 1).contiguous()

                image_input = torch.unsqueeze(image_bw, 0)

                output = torch.zeros(
                    (image_input.shape),
                    dtype=torch.float32,
                    device=self.models_processor.device,
                ).contiguous()

                match enhancer_type:
                    case "DeOldify-Artistic":
                        self.run_deoldify_artistic(image_input, output)
                    case "DeOldify-Stable":
                        self.run_deoldify_stable(image_input, output)
                    case "DeOldify-Video":
                        self.run_deoldify_video(image_input, output)

                output = torch.squeeze(output)

                t_resize_o = v2.Resize(
                    (h, w), interpolation=v2.InterpolationMode.BILINEAR, antialias=False
                )
                output = t_resize_o(output)

                # N-M09: Only scale [0, 1] normalized outputs to [0, 255] when the
                # input frame itself wasn't near-black (avoids amplifying near-black
                # [0, 255] frames by 255x and handles slight >1.0 bilinear overshoot).
                out_max, in_max = torch.stack([output.max(), image_bw.max()]).tolist()
                if out_max <= 1.05 and in_max > 5.0:
                    output = output * 255.0
                output = torch.clamp(output, 0, 255)

                img_float = img.type(torch.float32)

                output_yuv = faceutil.rgb_to_yuv(output, normalize=True)
                hires_yuv = faceutil.rgb_to_yuv(img_float, normalize=True)

                hires_yuv[1:3, :, :] = output_yuv[1:3, :, :]
                hires_rgb = faceutil.yuv_to_rgb(hires_yuv, normalize=True)

                # --- Fused Hardware Lerp Blending ---
                alpha = float(control["FrameEnhancerBlendSlider"]) / 100.0
                blended = torch.lerp(img_float, hires_rgb, alpha)

                img = torch.clamp(blended, 0, 255).type(torch.uint8)

            case "DDColor-Artistic" | "DDColor":
                render_factor = 384  # Restored to 384 as expected by your model export

                # Removed manual normalization, letting faceutil handle the 0-255 range
                orig_l = faceutil.rgb_to_lab(img, True)
                orig_l = orig_l[0:1, :, :]  # (1, h, w)

                # Resize per il modello
                t_resize_i = v2.Resize(
                    (render_factor, render_factor),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )
                image = t_resize_i(img)

                # Removed manual normalization
                img_l = faceutil.rgb_to_lab(image, True)

                img_l = img_l[0:1, :, :]  # (1, render_factor, render_factor)
                img_gray_lab = torch.cat(
                    (img_l, torch.zeros_like(img_l), torch.zeros_like(img_l)), dim=0
                )  # (3, render_factor, render_factor)

                img_gray_rgb = faceutil.lab_to_rgb(img_gray_lab)

                tensor_gray_rgb = torch.unsqueeze(
                    img_gray_rgb.type(torch.float32), 0
                ).contiguous()

                # Prepara il tensore per il modello (Added contiguous for safe VRAM binding)
                output_ab = torch.zeros(
                    (1, 2, render_factor, render_factor),
                    dtype=torch.float32,
                    device=self.models_processor.device,
                ).contiguous()

                # Esegui il modello
                match enhancer_type:
                    case "DDColor-Artistic":
                        self.run_ddcolor_artistic(
                            tensor_gray_rgb, output_ab
                        )  # Safe wrapper
                    case "DDColor":
                        self.run_ddcolor(tensor_gray_rgb, output_ab)  # Safe wrapper

                output_ab = output_ab.squeeze(0)  # (2, render_factor, render_factor)

                t_resize_o = v2.Resize(
                    (img.size(1), img.size(2)),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )
                output_lab_resize = t_resize_o(output_ab)

                # Combina il canale L originale con il risultato del modello
                output_lab = torch.cat(
                    (orig_l, output_lab_resize), dim=0
                )  # (3, original_H, original_W)

                # Convert LAB to RGB
                output_rgb = faceutil.lab_to_rgb(
                    output_lab, True
                )  # (3, original_H, original_W)

                # --- Fused Hardware Lerp Blending ---
                alpha = float(control["FrameEnhancerBlendSlider"]) / 100.0
                blended_img = torch.lerp(img.to(dtype=torch.float32), output_rgb, alpha)

                # Converti in uint8
                img = torch.clamp(blended_img, 0, 255).to(torch.uint8)

        return img
