from collections import OrderedDict
import logging
from typing import TYPE_CHECKING, Dict

import torch
import threading
import cv2
import numpy as np
from torchvision.transforms import v2
import torch.nn.functional as F

from app.processors.external.clipseg import CLIPDensePredT
from app.processors.models_data import models_dir

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker

logger = logging.getLogger(__name__)

_VGG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_VGG_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# --- SEGMENTATION DEGRADATION GUARD ---
# The Occluder and DFL XSeg models are trained on mostly-frontal faces and can
# collapse on extreme profiles, labelling the whole crop as "occluded". That zeroes
# swap_mask and the swap silently disappears for those frames.
#
# Both conditions must hold before we bypass a model, because a low face ratio on
# its own is ambiguous: it is also exactly what a correct prediction looks like when
# a hand or microphone really does cover most of the face. Only the combination of
# "extreme head angle" AND "almost nothing left of the face" indicates model failure
# rather than genuine heavy occlusion.
#
# yaw_deg is "degrees away from facing the camera" and may arrive on either of two
# scales: the 5-landmark pseudo-degrees from faceutil.calc_face_yaw_pitch(), or YawNet's
# true full-circle degrees folded by yaw_from_frontal(). One threshold serves both
# because they share their anchors -- 0 is frontal and ~90 is full profile in each -- and
# differ only in curvature between them. The codebase already treats >20 pseudo-degrees
# as the onset of profile (ProfileAngleMaskThresholdSlider), so 40 is clearly not
# frontal on either scale. YawNet additionally reports 90..180 for heads turned away,
# which can only make the guard more willing to fire on a head that really is facing
# away -- the case it exists for.
#
# NOT CALIBRATED against real footage: this is a plausible value, not a measured one.
# Both this and YAWNET_MIN_KAPPA want tuning on real material before being trusted.
_SEG_GUARD_MIN_ABS_YAW = 60.0
# Fraction of the 256x256 crop below which a profile face mask is considered collapsed.
_SEG_GUARD_MIN_FACE_RATIO = 0.10
# Degrees over which the safeguard ramps up above _SEG_GUARD_MIN_ABS_YAW.
_SEG_GUARD_YAW_RAMP_DEG = 15.0


class FaceMasks:
    """
    Manages mask generation and manipulation for face swapping.
    Handles FaceParser, Occluder, XSeg, CLIP, and VGG-based differencing.
    """

    # CelebAMask-HQ semantic classes representing visible facial features
    # (skin, brows, eyes, glasses, nose, inner mouth, upper/lower lip).
    # Excludes background (0), ears/earring (7-9), neck (14), necklace (15),
    # clothing (16), hair (17), and hat (18).
    _ORIGINAL_FACE_SEMANTIC_CLASSES = [1, 2, 3, 4, 5, 6, 10, 11, 12, 13]

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ):
        self.models_processor = models_processor
        self.function_worker = function_worker

        # Caches for morphological operations to avoid re-allocating tensors
        self._morph_kernels: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._morph_kernels_max_size = 64
        self._kernel_cache: Dict[tuple[str, str], torch.Tensor] = {}
        self._meshgrid_cache: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]] = (
            OrderedDict()
        )
        self._meshgrid_cache_max_size = 64

        # --- Thread safety locks for caches and lazy loading ---
        self._morph_cache_lock = threading.Lock()
        self._kernel_cache_lock = threading.Lock()
        self._meshgrid_cache_lock = threading.Lock()
        self._clip_load_lock = threading.Lock()

        self.clip_model_loaded = False
        self.active_models: set[str] = set()

    def unload_models(self):
        """Unloads all models managed by this class via the processor."""
        with self.models_processor.model_lock:
            for model_name in list(self.active_models):
                self.models_processor.unload_model(model_name)
            self.active_models.clear()
        with self._meshgrid_cache_lock:
            self._meshgrid_cache.clear()
        with self._kernel_cache_lock:
            self._kernel_cache.clear()
        with self._morph_cache_lock:
            self._morph_kernels.clear()

    # --- Inference Helpers ---

    @torch.no_grad()
    def _faceparser_labels(self, img_uint8_3x512x512: torch.Tensor) -> torch.Tensor:
        """
        Runs FaceParser on a 512x512 input.
        Returns: NATIVE 512x512 label tensor (Long).
        """
        model_name = "FaceParser"

        # Preprocessing: [0..255] -> [0..1] -> Resize to 512x512 if needed -> Normalize
        x = img_uint8_3x512x512.float().div(255.0)
        if x.shape[-2:] != (512, 512):
            x = v2.functional.resize(x, [512, 512], antialias=True)
        x = v2.functional.normalize(x, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        x = x.unsqueeze(0).contiguous()

        # ORT path — never hold model_lock across load_model() (prevents AB-BA deadlock)
        ort_session = self.models_processor.models.get(model_name)
        if not ort_session:
            ort_session = self.models_processor.load_model(model_name)
        if ort_session and model_name not in self.active_models:
            with self.models_processor.model_lock:
                self.active_models.add(model_name)

        if not ort_session:
            # Fallback empty labels
            return torch.zeros(
                (512, 512), dtype=torch.long, device=img_uint8_3x512x512.device
            )

        # Binding I/O
        out = torch.empty((1, 19, 512, 512), device=self.models_processor.device)
        io = ort_session.io_binding()
        io.bind_input(
            "input",
            self.models_processor.device_type,
            self.models_processor.binding_device_id,
            np.float32,
            (1, 3, 512, 512),
            x.data_ptr(),
        )
        io.bind_output(
            "output",
            self.models_processor.device_type,
            self.models_processor.binding_device_id,
            np.float32,
            (1, 19, 512, 512),
            out.data_ptr(),
        )

        # Handle Lazy TensorRT Build
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            self.function_worker.run_ort_with_iobinding(ort_session, io)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

        # Argmax to get class indices: (1, 19, 512, 512) -> (512, 512)
        labels_512 = out.argmax(dim=1).squeeze(0).to(torch.long)
        return labels_512

    # --- Mouth Processing Logic ---

    @torch.no_grad()
    def _enhance_and_align_swapped_mouth(
        self,
        swap_img: torch.Tensor,
        labels_swap: torch.Tensor,
        parameters: dict,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Isolates the inner mouth from the raw swap, applies Thresholded Edge-Aware
        Unsharp Masking (USM) if requested, and applies the user's Zoom (Scale)
        using Center of Mass for stable anchoring.
        """
        # Group labels for performance
        mouth_swap = (labels_swap == 11) | (labels_swap == 12) | (labels_swap == 13)
        inner_swap = labels_swap == 11
        lips_swap = (labels_swap == 12) | (labels_swap == 13)

        if inner_swap.sum() == 0:
            return None, None

        # FM-16: guard against empty mouth_swap before calling max()/min() on it
        if mouth_swap.sum() == 0:
            return None, None

        if swap_img.shape[-2:] != labels_swap.shape[-2:]:
            swap_img = v2.functional.resize(
                swap_img, list(labels_swap.shape[-2:]), antialias=True
            )
        enhanced_swap_img = swap_img.clone()

        # --- Thresholded Edge-Aware Unsharp Masking (USM) ---
        sharpen_amount = parameters.get("MouthParserStretchSharpenDecimalSlider", 0.0)

        if sharpen_amount > 0.0:
            y_ind, x_ind = torch.where(mouth_swap)
            # Add padding for processing (batched single D2H sync)
            y_lo, y_hi, x_lo, x_hi = torch.stack(
                [y_ind.min(), y_ind.max(), x_ind.min(), x_ind.max()]
            ).tolist()
            ymin, ymax = (
                max(0, int(y_lo) - 15),
                min(swap_img.shape[1], int(y_hi) + 15),
            )
            xmin, xmax = (
                max(0, int(x_lo) - 15),
                min(swap_img.shape[2], int(x_hi) + 15),
            )

            mouth_crop = swap_img[:, ymin:ymax, xmin:xmax].clone().float()

            # 1. Apply Gaussian Blur to find the base frequencies
            blurred_mouth = v2.functional.gaussian_blur(
                mouth_crop, kernel_size=5, sigma=1.0
            )

            # 2. Subtract blurred image from original to isolate edges
            high_freq_edges = mouth_crop - blurred_mouth

            # Threshold to protect smooth skin/noise
            # Only amplify edges if their magnitude is above 5.0 (out of 255)
            threshold = 3.0
            mask_edges = (torch.abs(high_freq_edges) > threshold).float()

            # 3. Add the amplified edges back to the original image ONLY where threshold is met
            sharpened_mouth = mouth_crop + (
                sharpen_amount * high_freq_edges * mask_edges
            )

            sharpened_mouth = torch.clamp(sharpened_mouth, 0.0, 255.0).to(
                swap_img.dtype
            )
            enhanced_swap_img[:, ymin:ymax, xmin:xmax] = sharpened_mouth

        # --- Alignment Logic (Statistical Anchoring) ---
        y_s_full, x_s_full = torch.where(mouth_swap)

        # X-axis centroid of the entire mouth (highly stable spatial reference)
        cx_s = x_s_full.float().mean()

        # FW-PERF-FIX: Pure GPU control flow (CUDA Sync Avoidance)
        # Using pure boolean tensor logic avoids CPU-GPU synchronization.
        mask_upper = labels_swap == 12
        has_upper = mask_upper.any()

        # Dynamically select the mask: if upper lip exists, use it. Otherwise, fallback to inner_swap.
        target_mask = mask_upper | (inner_swap & ~has_upper)
        y_s_target, _ = torch.where(target_mask)

        # FW-BUG-FIX: "Statistical Boundary" anchoring.
        # Calculates the teeth line by averaging all pixels of the target mask.
        mean_ys = y_s_target.float().mean()
        std_ys = y_s_target.float().std()

        # Gracefully handle NaN strictly on the GPU (e.g., if only 1 pixel is found, std is NaN)
        std_ys = torch.nan_to_num(std_ys, nan=0.0)

        # The center of the reference region + 1.5x its standard deviation = optimal teeth alignment line
        cy_s = mean_ys + 1.5 * std_ys

        mouthzoom = parameters.get("MouthParserStretchDecimalSlider", 1.05)

        # Affine transform parameters (batched single D2H sync)
        cx_s_val, cy_s_val = torch.stack([cx_s, cy_s]).tolist()
        affine_kwargs = {
            "angle": 0.0,
            "translate": [0.0, 0.0],
            "scale": mouthzoom,
            "shear": [0.0, 0.0],
            "center": [cx_s_val, cy_s_val],
        }

        overlay = v2.functional.affine(
            enhanced_swap_img,
            interpolation=v2.InterpolationMode.BILINEAR,
            **affine_kwargs,
        )

        inner_swap_transformed = v2.functional.affine(
            inner_swap.unsqueeze(0).float(),
            interpolation=v2.InterpolationMode.NEAREST,
            **affine_kwargs,
        ).squeeze(0)

        lips_swap_transformed = v2.functional.affine(
            lips_swap.unsqueeze(0).float(),
            interpolation=v2.InterpolationMode.NEAREST,
            **affine_kwargs,
        ).squeeze(0)

        lips_swap_transformed = self._dilate_binary(
            lips_swap_transformed, 1, mode="conv"
        )

        # Combine masks
        overlay_mask = inner_swap.float()
        overlay_mask = overlay_mask * (1.0 - lips_swap_transformed)
        overlay_mask = torch.minimum(overlay_mask, inner_swap_transformed)
        overlay_mask = self._dilate_binary(overlay_mask, 1, mode="conv")

        # Dynamic blur size based on mouth width to prevent harsh seams
        mouth_width = x_s_full.max() - x_s_full.min()
        dynamic_kernel = (
            int(mouth_width.item() * 0.15) | 1
        )  # 15% of width, force odd number
        dynamic_kernel = max(5, min(31, dynamic_kernel))  # Clamp between 5 and 31

        overlay_mask = v2.functional.gaussian_blur(
            overlay_mask.unsqueeze(0),
            kernel_size=dynamic_kernel,
            sigma=dynamic_kernel / 3.0,
        ).squeeze(0)

        # Multiply by inner_swap to prevent blur from bleeding onto the lips
        final_mask = overlay_mask * inner_swap.float()

        return overlay, final_mask

    @staticmethod
    def _estimate_cavity_color(
        img_orig: torch.Tensor, inner_orig: torch.Tensor
    ) -> torch.Tensor:
        """Estimate the natural dark oral-cavity RGB from the darkest interior pixels of inner_orig."""
        pix = img_orig.float().clamp(0.0, 255.0)[:, inner_orig]  # [3, N]
        if pix.shape[1] == 0:
            return torch.full(
                (3, 1, 1), 24.0, dtype=torch.float32, device=img_orig.device
            )
        lum = 0.299 * pix[0] + 0.587 * pix[1] + 0.114 * pix[2]
        k = max(1, int(pix.shape[1] * 0.25))
        dark_idx = torch.topk(lum, k=k, largest=False).indices
        cavity_rgb = pix[:, dark_idx].mean(dim=1)
        # If inner_orig is almost entirely bright teeth, damp luminance toward a natural
        # oral shadow ceiling while preserving natural hue ratios.
        cav_lum = 0.299 * cavity_rgb[0] + 0.587 * cavity_rgb[1] + 0.114 * cavity_rgb[2]
        if cav_lum > 85.0:
            cavity_rgb = cavity_rgb * (85.0 / cav_lum)
        return cavity_rgb.view(3, 1, 1)

    @staticmethod
    def _extrapolate_masked_image(
        img_3hw: torch.Tensor,
        valid_mask_hw: torch.Tensor,
        fallback_rgb_311: torch.Tensor,
        iterations: int = 6,
    ) -> torch.Tensor:
        """
        Extends valid pixels strictly inside ``valid_mask_hw`` outward without modifying
        interior pixels or pulling in outside lip/skin pixels during bilinear warping.
        """
        _, H, W = img_3hw.shape
        device = img_3hw.device
        out = fallback_rgb_311.expand(3, H, W).clone()

        y_idx, x_idx = torch.where(valid_mask_hw)
        if y_idx.numel() == 0:
            return out

        pad = iterations * 2 + 4
        y_lo, y_hi, x_lo, x_hi = torch.stack(
            [y_idx.min(), y_idx.max(), x_idx.min(), x_idx.max()]
        ).tolist()
        y0 = max(0, int(y_lo) - pad)
        y1 = min(H, int(y_hi) + pad + 1)
        x0 = max(0, int(x_lo) - pad)
        x1 = min(W, int(x_hi) + pad + 1)

        m_crop = valid_mask_hw[y0:y1, x0:x1].float().unsqueeze(0).unsqueeze(0)
        c_crop = (
            img_3hw[:, y0:y1, x0:x1].float().clamp(0.0, 255.0).unsqueeze(0) * m_crop
        )

        k5_m = torch.ones((1, 1, 5, 5), dtype=torch.float32, device=device)
        k5_c = torch.ones((3, 1, 5, 5), dtype=torch.float32, device=device)

        for _ in range(iterations):
            num = F.conv2d(c_crop, k5_c, padding=2, groups=3)
            den = F.conv2d(m_crop, k5_m, padding=2)
            has_fill = (den > 1e-4).float()
            filled = num / den.clamp_min(1e-6)
            unfilled = m_crop < 0.5
            c_crop = torch.where(unfilled, filled * has_fill, c_crop)
            m_crop = torch.maximum(m_crop, has_fill)

        fb_crop = fallback_rgb_311.unsqueeze(0)
        c_crop = torch.where(m_crop > 0.5, c_crop, fb_crop)
        out[:, y0:y1, x0:x1] = c_crop.squeeze(0)
        return out

    @torch.no_grad()
    def _enhance_and_align_original_mouth(
        self,
        img_orig: torch.Tensor,
        img_swap: torch.Tensor,
        labels_orig: torch.Tensor,
        labels_swap: torch.Tensor,
        parameters: dict,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Creates a rigidly aligned mouth overlay from the original image to the swap image.
        Uses the temporally stable statistical mouth/upper-lip anchor (2D area moments,
        rigid isotropic scale, angle=0) paired with clean edge-extended warping,
        uncontaminated oral-cavity fallback, 100% opaque inner-mouth masking, natural
        upper-lip contact shadow, localized optical lip-seam blending, and exact
        Porter-Duff tongue compositing.
        """
        device = img_orig.device
        H_orig, W_orig = labels_orig.shape
        H, W = labels_swap.shape

        # Do NOT carve inner_orig with Occluder/XSeg here: the main pipeline's Occluder/XSeg
        # already masks foreground obstacles in the final composite, whereas carving inner_orig
        # turns tongues/open mouths into shifted dark cavity holes and runs a redundant inference pass.
        inner_orig = labels_orig == 11
        inner_swap = labels_swap == 11

        # We strictly require the inner mouth.
        # If the mouth is closed (or completely covered), we cannot restore original teeth/tongue.
        if inner_orig.sum() == 0 or inner_swap.sum() == 0:
            return None, None

        mouth_orig = (labels_orig == 11) | (labels_orig == 12) | (labels_orig == 13)
        mouth_swap = (labels_swap == 11) | (labels_swap == 12) | (labels_swap == 13)

        if img_orig.shape[-2:] != labels_orig.shape[-2:]:
            img_orig = v2.functional.resize(
                img_orig, list(labels_orig.shape[-2:]), antialias=True
            )
        if img_swap.shape[-2:] != labels_swap.shape[-2:]:
            img_swap = v2.functional.resize(
                img_swap, list(labels_swap.shape[-2:]), antialias=True
            )

        upper_swap = labels_swap == 12
        lips_swap = (labels_swap == 12) | (labels_swap == 13)

        enhanced_img_orig = img_orig.clone()

        # --- Thresholded Edge-Aware Unsharp Masking (USM) ---
        sharpen_amount = parameters.get("MouthParserStretchSharpenDecimalSlider", 0.0)

        if sharpen_amount > 0.0:
            y_ind, x_ind = torch.where(mouth_orig)
            y_lo, y_hi, x_lo, x_hi = torch.stack(
                [y_ind.min(), y_ind.max(), x_ind.min(), x_ind.max()]
            ).tolist()
            ymin, ymax = (
                max(0, int(y_lo) - 15),
                min(img_orig.shape[1], int(y_hi) + 15),
            )
            xmin, xmax = (
                max(0, int(x_lo) - 15),
                min(img_orig.shape[2], int(x_hi) + 15),
            )

            mouth_crop = img_orig[:, ymin:ymax, xmin:xmax].clone().float()
            blurred_mouth = v2.functional.gaussian_blur(
                mouth_crop, kernel_size=5, sigma=1.0
            )
            high_freq_edges = mouth_crop - blurred_mouth

            threshold = 3.0
            mask_edges = (torch.abs(high_freq_edges) > threshold).float()

            sharpened_mouth = mouth_crop + (
                sharpen_amount * high_freq_edges * mask_edges
            )
            sharpened_mouth = torch.clamp(sharpened_mouth, 0.0, 255.0).to(
                img_orig.dtype
            )
            enhanced_img_orig[:, ymin:ymax, xmin:xmax] = sharpened_mouth

        # --- Alignment Logic (Proven 2D Statistical Anchoring) ---
        # Averages over the entire 2D pixel areas of mouth (11|12|13) and upper lip (12)
        # so 1-2px FaceParser boundary jitter under video motion does not shift the teeth.
        y_o_full, x_o_full = torch.where(mouth_orig)
        y_s_full, x_s_full = torch.where(mouth_swap)

        std_x_o = x_o_full.float().std()
        std_x_s = x_s_full.float().std()
        std_y_o = y_o_full.float().std()
        std_y_s = y_s_full.float().std()

        if (
            std_x_o <= 0.0
            or std_x_s <= 0.0
            or torch.isnan(std_x_o)
            or torch.isnan(std_x_s)
            or std_y_o <= 0.0
            or std_y_s <= 0.0
            or torch.isnan(std_y_o)
            or torch.isnan(std_y_s)
        ):
            return None, None

        mouthzoom = float(parameters.get("MouthParserStretchDecimalSlider", 1.05))
        scale = ((std_x_s / std_x_o) * mouthzoom).clamp(0.25, 4.0)

        # 2. X-AXIS CENTROID (full mouth area)
        cx_o = x_o_full.float().mean()
        cx_s = x_s_full.float().mean()

        # 3. Y-AXIS ANCHORING (Statistical boundary of upper lip, pure GPU control flow)
        mask_o_upper = labels_orig == 12
        has_o_upper = mask_o_upper.any()
        target_mask_o = mask_o_upper | (mouth_orig & ~has_o_upper)
        y_o_target, _ = torch.where(target_mask_o)
        mean_yo = y_o_target.float().mean()
        std_yo = torch.nan_to_num(y_o_target.float().std(), nan=0.0)
        cy_o = mean_yo + 1.5 * std_yo

        mask_s_upper = labels_swap == 12
        has_s_upper = mask_s_upper.any()
        target_mask_s = mask_s_upper | (mouth_swap & ~has_s_upper)
        y_s_target, _ = torch.where(target_mask_s)
        mean_ys = y_s_target.float().mean()
        std_ys = torch.nan_to_num(y_s_target.float().std(), nan=0.0)
        cy_s = mean_ys + 1.5 * std_ys

        inv_scale = 1.0 / scale.clamp_min(1e-4)

        y_base = torch.arange(H, device=device, dtype=torch.float32).view(H, 1)
        x_base = torch.arange(W, device=device, dtype=torch.float32).view(1, W)

        xo_aff = cx_o + (x_base - cx_s) * inv_scale
        yo_aff = cy_o + (y_base - cy_s) * inv_scale
        u_grid = (2.0 * (xo_aff + 0.5) / float(W_orig)) - 1.0
        v_grid = (2.0 * (yo_aff + 0.5) / float(H_orig)) - 1.0
        grid_aff = torch.stack(
            [u_grid.expand(H, W), v_grid.expand(H, W)], dim=-1
        ).unsqueeze(0)

        # --- Pre-warp clean edge extension (prevents original lip bleed into teeth/cavity) ---
        cavity_rgb = self._estimate_cavity_color(enhanced_img_orig, inner_orig)
        eroded_inner = self._dilate_binary(inner_orig.float(), -1, mode="conv") > 0.5
        extrap_seed = (
            eroded_inner if eroded_inner.sum() >= 0.5 * inner_orig.sum() else inner_orig
        )
        extended_orig = self._extrapolate_masked_image(
            enhanced_img_orig, extrap_seed, cavity_rgb, iterations=6
        )

        # Single rigid isotropic warp of edge-extended original mouth & its validity mask
        overlay = F.grid_sample(
            extended_orig.unsqueeze(0),
            grid_aff,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).squeeze(0)

        inner_orig_warped = (
            F.grid_sample(
                inner_orig.float().unsqueeze(0).unsqueeze(0),
                grid_aff,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            .squeeze(0)
            .squeeze(0)
            .clamp(0.0, 1.0)
        )

        # --- Clean Oral-Cavity Background (Zero Swapped-Teeth Contamination) ---
        w_s = (x_s_full.max() - x_s_full.min()).float().clamp_min(1.0)
        cavity_blur_pct = (
            max(0.0, float(parameters.get("MouthOriginalCavityBlurSlider", 15))) / 100.0
        )

        # Clamp any bright teeth out of the spatial cavity base, then smooth cleanly
        cavity_field = torch.minimum(overlay, cavity_rgb * 1.35 + 8.0)
        if cavity_blur_pct > 0.0:
            blur_kernel = max(3, min(121, int(w_s.item() * cavity_blur_pct) | 1))
            cavity_field = v2.functional.gaussian_blur(
                cavity_field, kernel_size=blur_kernel, sigma=blur_kernel / 3.0
            )
            # Blend smoothly toward pure cavity_rgb as blur amount rises
            smooth_mix = min(0.75, cavity_blur_pct * 1.5)
            cavity_field = cavity_field * (1.0 - smooth_mix) + cavity_rgb * smooth_mix

        cavity_gamma = max(
            0.05, float(parameters.get("MouthOriginalCavityDarkenDecimalSlider", 1.30))
        )
        dark_cavity = (
            torch.pow((cavity_field / 255.0).clamp(0.0, 1.0), cavity_gamma) * 255.0
        )

        # Original Cavity Blending: blends between dark cavity shadow and clean edge-extended
        # original inner mouth (never pasting original lips).
        cavity_blend = max(
            0.0,
            min(
                1.0,
                float(parameters.get("MouthOriginalCavityBlendingDecimalSlider", 0.0)),
            ),
        )
        cavity_background = dark_cavity * (1.0 - cavity_blend) + overlay * cavity_blend

        # Transition alpha built strictly from inner_orig_warped (NOT clipped to inner_swap)
        # so NO cavity ring appears around the lip boundary where original mouth covers swap.
        # Keeps 100% crisp original content inside inner_orig_warped and softly feathers outward
        # only into genuine interior gaps.
        trans_k = (
            max(3, min(15, int(w_s.item() * min(cavity_blur_pct, 0.10)) | 1))
            if cavity_blur_pct > 0.0
            else 3
        )
        orig_blurred = v2.functional.gaussian_blur(
            inner_orig_warped.unsqueeze(0),
            kernel_size=trans_k,
            sigma=max(0.8, trans_k / 3.0),
        ).squeeze(0)
        # Scale blurred edge by 2x so the step boundary (0.5) stays continuous (1.0 -> 0.0)
        orig_content_alpha = torch.maximum(
            inner_orig_warped, (orig_blurred * 2.0).clamp(0.0, 1.0)
        ).clamp(0.0, 1.0)

        cavity_layer = overlay * orig_content_alpha + cavity_background * (
            1.0 - orig_content_alpha
        )

        # --- Natural Lip Contact Shadow (Ambient Occlusion strictly inside inner_swap) ---
        # Places the original teeth physically behind the overhanging swapped upper lip
        # without ever touching or thinning the swapped lips themselves.
        lip_shadow = max(
            0.0,
            min(
                1.0,
                float(parameters.get("MouthOriginalLipShadowDecimalSlider", 0.25)),
            ),
        )
        inner_f = inner_swap.float()
        if lip_shadow > 0.0:
            upper_prox = v2.functional.gaussian_blur(
                upper_swap.float().unsqueeze(0), kernel_size=9, sigma=2.0
            ).squeeze(0)
            upper_ao = (upper_prox * 2.0).clamp(0.0, 1.0)

            lower_prox = v2.functional.gaussian_blur(
                (labels_swap == 13).float().unsqueeze(0), kernel_size=7, sigma=1.5
            ).squeeze(0)
            lower_ao = (lower_prox * 2.0).clamp(0.0, 1.0)

            ao_field = (upper_ao + 0.30 * lower_ao).clamp(0.0, 1.0) * inner_f
            shadow_gain = 1.0 - (lip_shadow * 0.65) * ao_field
            cavity_layer = cavity_layer * shadow_gain.unsqueeze(0)

        # --- Coverage Gate & Seamless Optical Lip-Junction Integration ---
        # Never expand extruded bright teeth outward onto the swapped lips (which thins
        # the lips and creates a double border line). Instead:
        # 1. Keep inner_swap 100% opaque (0% swapped-teeth bleed).
        # 2. Form the swapped-teeth-free composite and apply a light optical lens blur
        #    ONLY along a tight boundary ribbon (2px inward + 1px inner lip AA rim) so
        #    the swapped lip color blends seamlessly into the shadowed mouth edge while
        #    leaving 100% of the lip body and interior teeth sharpness untouched.
        content_overlap = torch.minimum(inner_f, (inner_orig_warped > 0.5).float())
        if content_overlap.sum() == 0:
            final_mask = torch.zeros((H, W), dtype=torch.float32, device=device)
        else:
            lip_blur = max(
                0.0,
                min(
                    1.0,
                    float(parameters.get("MouthOriginalLipBlurDecimalSlider", 0.50)),
                ),
            )
            if lip_blur <= 0.0:
                final_mask = inner_f
            else:
                img_swap_f = img_swap.float().clamp(0.0, 255.0)
                clean_comp = img_swap_f * (1.0 - inner_f) + cavity_layer * inner_f

                blur_sigma = 0.70 + 0.90 * lip_blur
                soft_comp = v2.functional.gaussian_blur(
                    clean_comp, kernel_size=5, sigma=blur_sigma
                )

                # Tight 2px inward ribbon (protects interior teeth sharpness)
                eroded_2 = self._dilate_binary(inner_f, -2, mode="conv")
                inner_ribbon = (inner_f - eroded_2).clamp(0.0, 1.0)

                # Single 1px inner lip AA rim (never thins lip body beyond 1px)
                dilated_1 = self._dilate_binary(inner_f, 1, mode="conv")
                outer_rim_1px = (dilated_1 - inner_f).clamp(
                    0.0, 1.0
                ) * lips_swap.float()

                # Inside inner_swap: blend clean_comp -> soft_comp on the 2px inner ribbon
                inner_mix = (lip_blur * inner_ribbon).unsqueeze(0)
                integrated_inner = (
                    cavity_layer * (1.0 - inner_mix) + soft_comp * inner_mix
                )

                # On the 1px outer lip rim: supply soft_comp with alpha = lip_blur so
                # caller's `swap * (1 - mask) + overlay * mask` yields a single smooth
                # symmetric optical transition with zero double line and zero lip thinning.
                cavity_layer = torch.where(
                    outer_rim_1px.unsqueeze(0) > 0.5, soft_comp, integrated_inner
                )
                final_mask = torch.maximum(inner_f, lip_blur * outer_rim_1px).clamp(
                    0.0, 1.0
                )

        # PHASE 2: ALIGNED TONGUE OVERRIDE (uses rigid affine transform outside inner_swap)
        tongue_alpha = None
        tongue_overlay = None
        if parameters.get("RestoreTongueToggle", False):
            candidate_orig = ((labels_orig == 11) | (labels_orig == 13)).float()
            candidate_orig_transformed = (
                F.grid_sample(
                    candidate_orig.unsqueeze(0).unsqueeze(0),
                    grid_aff,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                )
                .squeeze(0)
                .squeeze(0)
            )

            y_inner_s, _ = torch.where(inner_swap)
            cavity_s_h = (
                (y_inner_s.max() - y_inner_s.min()).float()
                if len(y_inner_s) > 0
                else 0.0
            )

            # The physical mouth hole must be open to allow a tongue
            if (
                len(y_s_full) > 0
                and candidate_orig_transformed.sum() > 0
                and cavity_s_h > 4.0
            ):
                y_swap_bottom = y_s_full.max().float()
                mouth_s_w = (x_s_full.max() - x_s_full.min()).float() + 1e-5
                mouth_s_h = (y_s_full.max() - y_s_full.min()).float() + 1e-5

                # Create the Spill Zone (Below the swapped mouth + 2 pixel alignment buffer)
                y_coords = torch.arange(
                    candidate_orig_transformed.shape[0],
                    device=candidate_orig_transformed.device,
                ).view(-1, 1)
                spill_zone_mask = (y_coords > (y_swap_bottom + 2.0)).float()

                raw_spill = candidate_orig_transformed * spill_zone_mask
                y_spill, x_spill = torch.where(raw_spill > 0.5)

                # Ignore micro-noise (spill must be physically > 4 pixels deep)
                if len(y_spill) > 10 and (y_spill.max() - y_spill.min()).float() > 4.0:
                    spill_w = (x_spill.max() - x_spill.min()).float()
                    spill_depth = (y_spill.max() - y_spill.min()).float()

                    spill_w_ratio = spill_w / mouth_s_w
                    spill_depth_ratio = spill_depth / mouth_s_h

                    # SHAPE GUARDS
                    is_localized = (
                        spill_w_ratio < 0.70
                    )  # Narrow enough to be a standard tongue
                    is_deep = (
                        spill_depth_ratio > 0.12
                    )  # Deep enough to definitively be a protrusion
                    is_massive = (
                        spill_depth_ratio > 0.22
                    )  # "Deep Override": So deep it physically must be a tongue, ignoring width limits

                    if is_deep and (is_localized or is_massive):
                        padding = int(mouth_s_w * 0.10)
                        xs_lo, xs_hi = torch.stack(
                            [x_spill.min(), x_spill.max()]
                        ).tolist()
                        x_min = max(0, int(xs_lo) - padding)
                        x_max = min(
                            candidate_orig_transformed.shape[1],
                            int(xs_hi) + padding,
                        )

                        horizontal_mask = torch.zeros_like(candidate_orig_transformed)
                        horizontal_mask[:, x_min:x_max] = 1.0

                        tongue_base = candidate_orig_transformed * horizontal_mask

                        # Shield the SWAPPED upper lip to protect lips
                        upper_lip_swap = (labels_swap == 12).float()
                        shield = self._dilate_binary(upper_lip_swap, 3, mode="pool")

                        raw_tongue = tongue_base * (1.0 - shield)
                        raw_tongue = self._dilate_binary(
                            raw_tongue, 2, mode="pool"
                        )  # Fill gaps

                        # TONGUE HOLE FILLING (OpenCV Contours)
                        tongue_np = (raw_tongue.cpu().numpy() * 255).astype(np.uint8)
                        contours, _ = cv2.findContours(
                            tongue_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        if len(contours) > 0:
                            cv2.drawContours(
                                tongue_np, contours, -1, 255, thickness=cv2.FILLED
                            )

                        raw_tongue = (
                            torch.from_numpy(tongue_np).to(
                                device=raw_tongue.device, dtype=torch.float32
                            )
                            / 255.0
                        )

                        blend_val = parameters.get("TongueBlurDecimalSlider", 0.35)
                        if blend_val > 1.0:
                            blend_val = blend_val / 100.0

                        blur_k = max(3, min(35, int(blend_val * 50) | 1))

                        tongue_alpha = v2.functional.gaussian_blur(
                            raw_tongue.unsqueeze(0),
                            kernel_size=blur_k,
                            sigma=blur_k / 3.0,
                        ).squeeze(0)

                        tongue_overlay = F.grid_sample(
                            enhanced_img_orig.float().unsqueeze(0),
                            grid_aff,
                            mode="bilinear",
                            padding_mode="border",
                            align_corners=False,
                        ).squeeze(0)

        # Composite the final overlay using exact Porter-Duff "tongue OVER mouth"
        # so cavity_layer (weighted by mouth_mask) NEVER leaks into the blurred
        # tongue feather on the chin outside the inner mouth opening.
        if tongue_alpha is not None and tongue_overlay is not None:
            mouth_mask = final_mask
            tongue_a = tongue_alpha.clamp(0.0, 1.0)
            combined_mask = (tongue_a + mouth_mask * (1.0 - tongue_a)).clamp(0.0, 1.0)
            num = tongue_overlay * tongue_a.unsqueeze(0) + cavity_layer * (
                mouth_mask * (1.0 - tongue_a)
            ).unsqueeze(0)
            overlay = torch.where(
                combined_mask.unsqueeze(0) > 1e-6,
                num / combined_mask.unsqueeze(0).clamp_min(1e-6),
                cavity_layer,
            )
            final_mask = combined_mask
        else:
            overlay = cavity_layer

        return overlay, final_mask

    def get_mouth_overlay(
        self, swap_img: torch.Tensor, original_img: torch.Tensor, parameters: dict
    ) -> tuple[torch.Tensor | None, torch.Tensor | None] | None:
        """
        Public helper to retrieve the mouth overlay based on UI parameters.
        Routes to original mouth alignment or swapped mouth enhancement & zoom.
        """
        if not parameters.get("MouthParserStretchToggle", False):
            return None

        labels_swap = self._faceparser_labels(swap_img)

        if parameters.get("MouthParserStretchOriginalToggle", False):
            labels_orig = self._faceparser_labels(original_img)

            return self._enhance_and_align_original_mouth(
                img_orig=original_img,
                img_swap=swap_img,
                labels_orig=labels_orig,
                labels_swap=labels_swap,
                parameters=parameters,
            )
        else:
            return self._enhance_and_align_swapped_mouth(
                swap_img, labels_swap, parameters
            )

    # --- Main Mask Processing Pipeline ---

    @torch.no_grad()
    def process_masks_and_masks(
        self,
        swap_restorecalc: torch.Tensor,
        original_face_512: torch.Tensor,
        parameters: dict,
        control: dict,
        labels_orig: torch.Tensor | None = None,
        skip_face_parser_mask: bool = False,
    ) -> dict:
        """
        Generates all necessary masks (FaceParser, Mouth, Texture) based on settings.

        Args:
            swap_restorecalc: The swapped/restored face tensor.
            original_face_512: The original face tensor.
            parameters: Global parameters.
            control: UI controls.
            labels_orig: Optional precomputed 512x512 FaceParser labels for original_face_512.
            skip_face_parser_mask: When True, skips building ``FaceParser_mask`` (used when
                ``FaceParserEndToggle`` defers the FaceParser mask to pipeline end).

        Returns:
            Dictionary containing the generated masks.
        """
        device = self.models_processor.device
        mode = control.get("DilatationTypeSelection", "conv")
        result = {"swap_formask": swap_restorecalc}

        target_h, target_w = swap_restorecalc.shape[1], swap_restorecalc.shape[2]

        # OPTIMIZED: Replaced expensive class instantiation with a lightweight functional wrapper.
        # Removed antialias=True to prevent ringing artifacts (values shooting below 0.0 or above 1.0)
        # on hard edges, which caused VRAM fragmentation and unpredictable alpha blending.
        def resize_to_target(
            tensor: torch.Tensor,
            interp_mode: v2.InterpolationMode = v2.InterpolationMode.BILINEAR,
        ) -> torch.Tensor:
            return v2.functional.resize(
                tensor,
                [target_h, target_w],
                interpolation=interp_mode,
                antialias=False,
            )

        # --- Check Requirements ---
        need_face_parser_mask = (
            bool(parameters.get("FaceParserEnableToggle", False))
            and not skip_face_parser_mask
        )
        need_texture_exclude_mask = bool(
            parameters.get("TransferTextureEnableToggle", False)
            and parameters.get("ExcludeMaskEnableToggle", False)
        )
        need_xseg_mouth_protection = bool(
            parameters.get("DFLXSegEnableToggle", False)
            and parameters.get("XSegExcludeInnerMouthToggle", False)
        )
        need_xseg_mouth_mask = bool(
            parameters.get("DFLXSegEnableToggle", False)
            and parameters.get("XSegMouthEnableToggle", False)
            and (
                parameters.get("DFLXSegSizeSlider", 0)
                != parameters.get("DFLXSeg2SizeSlider", 0)
                or parameters.get("OccluderXSegBlurSlider", 0)
                != parameters.get("XSeg2BlurSlider", 0)
            )
        )

        labels_swap = None

        # Run FaceParser on swapped face only if at least one active mask consumes it
        if (
            need_face_parser_mask
            or need_texture_exclude_mask
            or need_xseg_mouth_mask
            or need_xseg_mouth_protection
        ):
            labels_swap = self._faceparser_labels(swap_restorecalc)

        # Run FaceParser on original face only when needed and not already cached
        need_orig_labels = need_face_parser_mask or need_texture_exclude_mask
        if need_orig_labels and labels_orig is None:
            labels_orig = self._faceparser_labels(original_face_512)

        # ---------- 1. XSEG MOUTH PROTECTION ----------
        if need_xseg_mouth_protection and labels_swap is not None:
            # Class 11: Inner Mouth, 12: Upper Lip, 13: Lower Lip
            # We include lips to ensure XSeg doesn't cut into the lip boundaries.
            m = self._mask_from_labels_lut(labels_swap, [11, 12, 13])
            m = self._dilate_binary(m, 2, mode="conv")
            result["inner_mouth_protection"] = (
                resize_to_target(m.unsqueeze(0)).clamp(0, 1).squeeze()
            )

        # Debug mouth-region mask (inner mouth + lips), used only for preview contour.
        show_mouth_debug = bool(
            parameters.get("AutoMouthShowDebugOutlineToggle", False)
        )
        if show_mouth_debug and labels_swap is not None:
            mouth_debug = self._mask_from_labels_lut(labels_swap, [11, 12, 13])
            result["mouth_debug"] = (
                resize_to_target(mouth_debug.unsqueeze(0)).clamp(0, 1).squeeze()
            )

        # ---------- 2. MOUTH MASK (Grouped Optimization) ----------
        if need_xseg_mouth_mask and labels_swap is not None:
            mouth = torch.zeros((512, 512), device=device, dtype=torch.float32)
            mouth_groups: dict = {}
            mouth_specs = {
                11: "XsegMouthParserSlider",
                12: "XsegUpperLipParserSlider",
                13: "XsegLowerLipParserSlider",
            }

            for cls, pname in mouth_specs.items():
                val = int(parameters.get(pname, 0))
                if val not in mouth_groups:
                    mouth_groups[val] = []
                mouth_groups[val].append(cls)

            for val, classes in mouth_groups.items():
                if val:
                    m = self._mask_from_labels_lut(labels_swap, classes)
                    m = self._dilate_binary(m, val, mode)
                    mouth = torch.maximum(mouth, m)

            result["mouth"] = resize_to_target(mouth.unsqueeze(0)).clamp(0, 1).squeeze()

        # ---------- 3. FACEPARSER MASK (Grouped Optimization) ----------
        if need_face_parser_mask and labels_swap is not None:
            fp = torch.zeros((512, 512), device=device, dtype=torch.float32)
            fp_groups: dict = {}
            face_classes = {
                1: "FaceParserSlider",
                2: "LeftEyebrowParserSlider",
                3: "RightEyebrowParserSlider",
                4: "LeftEyeParserSlider",
                5: "RightEyeParserSlider",
                6: "EyeGlassesParserSlider",
                10: "NoseParserSlider",
                11: "MouthParserSlider",
                12: "UpperLipParserSlider",
                13: "LowerLipParserSlider",
                14: "NeckParserSlider",
                17: "HairParserSlider",
            }
            mouth_inside = parameters.get("MouthParserInsideToggle", False)
            upper_teeth_keep_mask = None
            if (
                parameters.get("AutoMouthUpperTeethExcludeActive", False)
                and labels_swap is not None
            ):
                upper_teeth_keep_mask = self._build_upper_teeth_keep_mask(
                    labels_swap, swap_restorecalc
                )

            if show_mouth_debug and upper_teeth_keep_mask is not None:
                result["mouth_debug_teeth"] = (
                    resize_to_target(upper_teeth_keep_mask.unsqueeze(0))
                    .clamp(0, 1)
                    .squeeze()
                )

            for cls, pname in face_classes.items():
                val = int(parameters.get(pname, 0))
                if val == 0:
                    continue
                is_min = mouth_inside and cls == 11
                key = (val, is_min)
                if key not in fp_groups:
                    fp_groups[key] = []
                fp_groups[key].append(cls)

            for (val, is_min), classes in fp_groups.items():
                m1 = self._mask_from_labels_lut(labels_swap, classes)
                if labels_orig is not None:
                    m2 = self._mask_from_labels_lut(labels_orig, classes)
                    m_pair = torch.stack([m1, m2], dim=0).unsqueeze(1)
                    m_pair = self._dilate_binary(m_pair, val, mode)
                    m1, m2 = m_pair[0, 0], m_pair[1, 0]
                    if is_min:
                        comb = torch.minimum(m1, m2)
                    else:
                        comb = torch.maximum(m1, m2)
                else:
                    m1 = self._dilate_binary(m1, val, mode)
                    comb = m1

                if upper_teeth_keep_mask is not None and 11 in classes:
                    comb = comb * (1.0 - upper_teeth_keep_mask)

                fp = torch.maximum(fp, comb)

            # Enforce keep mask after all classes so dilated lips cannot
            # reclaim the teeth area.
            if upper_teeth_keep_mask is not None:
                fp = fp * (1.0 - upper_teeth_keep_mask)

            # Recompute mouth-only dilated mask ONLY when debug outline is enabled.
            if show_mouth_debug:
                _fp_mouth = torch.zeros((512, 512), device=device, dtype=torch.float32)
                for _cls, _pname in [
                    (11, "MouthParserSlider"),
                    (12, "UpperLipParserSlider"),
                    (13, "LowerLipParserSlider"),
                ]:
                    _val = int(parameters.get(_pname, 0))
                    if _val > 0:
                        _m = self._mask_from_labels_lut(labels_swap, [_cls])
                        _m = self._dilate_binary(_m, _val, mode)
                        _fp_mouth = torch.maximum(_fp_mouth, _m)
                if _fp_mouth.sum() > 0:
                    result["mouth_debug"] = (
                        resize_to_target(_fp_mouth.unsqueeze(0)).clamp(0, 1).squeeze()
                    )

            face_blur = int(parameters.get("FaceBlurParserSlider", 0) or 0)
            if face_blur > 0:
                k_f = face_blur * 2 + 1
                s_f = (face_blur + 1) * 0.2
                fp = (
                    v2.functional.gaussian_blur(
                        fp.unsqueeze(0).unsqueeze(0), [k_f, k_f], [s_f, s_f]
                    )
                    .squeeze()
                    .clamp(0.0, 1.0)
                )

            mask_high_res = (1.0 - fp).clamp(0.0, 1.0)

            # Apply FaceParserBlendSlider strictly to facial-part exclusions (1.0 - fp)
            # BEFORE background and original-occlusion gating so blending brows/eyes/lips
            # never lifts occluded shoulders, hands, hair, or background above 0.0.
            face_blend = float(parameters.get("FaceParserBlendSlider", 0) or 0)
            if face_blend > 0.0:
                mask_high_res = (mask_high_res + face_blend / 100.0).clamp(0.0, 1.0)

            # BackgroundParserSlider + BackgroundBlurParserSlider:
            # Morphologically adjusts both swapped-face and original-face background
            # masks (classes 0=bg, 14=neck, 15=necklace, 16=cloth, 17=hair, 18=hat)
            # symmetrically with -bg_val (positive grows face / erodes bg, negative
            # shrinks face / dilates bg), then unions via torch.maximum(bg_m1, bg_m2).
            # Blurred independently with BackgroundBlurParserSlider.
            # Strict no-op when BackgroundParserSlider == 0.
            bg_val = int(parameters.get("BackgroundParserSlider", 0) or 0)
            if bg_val != 0:
                bg_classes = [0, 14, 15, 16, 17, 18]
                bg_m1 = self._mask_from_labels_lut(labels_swap, bg_classes)
                if labels_orig is not None:
                    bg_m2 = self._mask_from_labels_lut(labels_orig, bg_classes)
                    bg_pair = torch.stack([bg_m1, bg_m2], dim=0).unsqueeze(1)
                    bg_pair = self._dilate_binary(bg_pair, -bg_val, mode)
                    bg_m1, bg_m2 = bg_pair[0, 0], bg_pair[1, 0]
                    bg_comb = torch.maximum(bg_m1, bg_m2)
                else:
                    bg_comb = self._dilate_binary(bg_m1, -bg_val, mode)
                fg_mask = 1.0 - bg_comb
                bg_blur = int(parameters.get("BackgroundBlurParserSlider", 0) or 0)
                if bg_blur > 0:
                    k_b = bg_blur * 2 + 1
                    s_b = (bg_blur + 1) * 0.2
                    fg_mask = (
                        v2.functional.gaussian_blur(
                            fg_mask.unsqueeze(0).unsqueeze(0), [k_b, k_b], [s_b, s_b]
                        )
                        .squeeze()
                        .clamp(0.0, 1.0)
                    )
                mask_high_res = mask_high_res * fg_mask

            # When Semantic Occlusion Gate is active (with Occluder or XSeg), let it take
            # precedence so its Size slider controls the visible-face gate without double-feathering.
            semantic_gate_active = bool(
                parameters.get("SemanticOcclusionGateToggle", False)
                and (
                    parameters.get("OccluderEnableToggle", False)
                    or parameters.get("DFLXSegEnableToggle", False)
                )
            )
            if (
                parameters.get("FaceParserRespectOcclusionsToggle", False)
                and not semantic_gate_active
                and labels_orig is not None
            ):
                occ_blur = max(
                    2, int(parameters.get("BackgroundBlurParserSlider", 0) or 0)
                )
                orig_face_gate = self.build_original_face_occlusion_gate(
                    labels_orig, dilate_px=2, blur_radius=occ_blur, mode=mode
                )
                if orig_face_gate is not None:
                    mask_high_res = mask_high_res * orig_face_gate

            mask_final = resize_to_target(mask_high_res.unsqueeze(0)).clamp(0.0, 1.0)
            result["FaceParser_mask"] = mask_final

        # ---------- 4. TEXTURE EXCLUDE ----------
        if need_texture_exclude_mask and labels_swap is not None:
            tex = torch.zeros((512, 512), device=device, dtype=torch.float32)
            tex_o = torch.zeros((512, 512), device=device, dtype=torch.float32)

            tex_specs = {
                1: "FaceParserTextureSlider",
                2: "EyebrowParserTextureSlider",
                3: "EyebrowParserTextureSlider",
                4: "EyeParserTextureSlider",
                5: "EyeParserTextureSlider",
                10: "NoseParserTextureSlider",
                11: "MouthParserTextureSlider",
                12: "MouthParserTextureSlider",
                13: "MouthParserTextureSlider",
                14: "NeckParserTextureSlider",
            }

            face_val = int(parameters.get(tex_specs[1], 0))
            if face_val > 0:
                blend = parameters.get("FaceParserTextureSlider", 0) / 10.0
                m_s = self._mask_from_labels_lut(labels_swap, [1]) * blend
                tex = torch.maximum(tex, m_s)
                if labels_orig is not None:
                    m_o = self._mask_from_labels_lut(labels_orig, [1]) * blend
                    tex_o = torch.maximum(tex_o, m_o)

            tex_groups: dict = {}
            for cls, pname in tex_specs.items():
                if cls == 1:
                    continue
                val = int(parameters.get(pname, 0))
                if val == 0:
                    continue
                if val not in tex_groups:
                    tex_groups[val] = []
                tex_groups[val].append(cls)

            blend_scale = max(
                0.0,
                min(
                    1.0,
                    1.0
                    + float(parameters.get("FaceParserBlendTextureSlider", 0)) / 100.0,
                ),
            )

            # Deterministic two-pass application: all positive additions (d > 0) first,
            # then all negative subtractions (d < 0), scaling only active feature pixels.
            for d, classes in tex_groups.items():
                if d <= 0:
                    continue
                m_s = self._mask_from_labels_lut(labels_swap, classes)
                m_o = (
                    self._mask_from_labels_lut(labels_orig, classes)
                    if labels_orig is not None
                    else torch.zeros_like(m_s)
                )
                m_s = self._dilate_binary(m_s, d, mode) * blend_scale
                m_o = self._dilate_binary(m_o, d, mode) * blend_scale
                tex = torch.maximum(tex, m_s)
                tex_o = torch.maximum(tex_o, m_o)

            for d, classes in tex_groups.items():
                if d >= 0:
                    continue
                d_abs = abs(d)
                m_s = self._mask_from_labels_lut(labels_swap, classes)
                m_o = (
                    self._mask_from_labels_lut(labels_orig, classes)
                    if labels_orig is not None
                    else torch.zeros_like(m_s)
                )
                m_s = self._dilate_binary(m_s, d_abs, mode) * blend_scale
                m_o = self._dilate_binary(m_o, d_abs, mode) * blend_scale
                sub = torch.maximum(m_s, m_o)
                tex = (tex - sub).clamp_min(0)
                tex_o = (tex_o - sub).clamp_min(0)

            comb = torch.minimum(1.0 - tex.clamp(0, 1), 1.0 - tex_o.clamp(0, 1))
            result["texture_mask"] = comb.unsqueeze(0).clamp(0, 1)

        if labels_orig is not None:
            result["labels_orig"] = labels_orig

        return result

    # --- Morphological Helpers ---

    def _get_circle_kernel(self, r: int, device: str) -> torch.Tensor:
        key = (int(r), str(device))

        # Thread-safe LRU read
        with self._morph_cache_lock:
            k = self._morph_kernels.get(key)
            if k is not None:
                self._morph_kernels.move_to_end(key)
                return k

        rr = int(r)

        ys, xs = torch.meshgrid(
            torch.arange(-rr, rr + 1, device=device),
            torch.arange(-rr, rr + 1, device=device),
            indexing="ij",
        )
        kernel = ((xs * xs + ys * ys) <= rr * rr).float().unsqueeze(0).unsqueeze(0)

        # Thread-safe LRU write
        with self._morph_cache_lock:
            if key in self._morph_kernels:
                self._morph_kernels.move_to_end(key)
            else:
                if len(self._morph_kernels) >= getattr(
                    self, "_morph_kernels_max_size", 64
                ):
                    self._morph_kernels.popitem(last=False)
                self._morph_kernels[key] = kernel

        return kernel

    def _dilate_binary(
        self, m: torch.Tensor, r: int, mode: str = "conv"
    ) -> torch.Tensor:
        """Applies dilation (r > 0) or erosion (r < 0) to a binary mask."""
        if r == 0:
            return m
        squeeze_back = False
        if m.dim() == 2:
            m_in = m.unsqueeze(0).unsqueeze(0)
            squeeze_back = True
        elif m.dim() == 4:
            m_in = m
        else:
            raise ValueError(f"_dilate_binary: unsupported shape {m.shape}")

        rr = abs(int(r))
        erode = r < 0
        work = (1.0 - m_in) if erode else m_in

        if mode == "pool":
            out = F.max_pool2d(work, kernel_size=2 * rr + 1, stride=1, padding=rr)
            out = (out > 0).float()
        elif mode == "iter_pool":
            out = work
            for _ in range(rr):
                out = F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
            out = (out > 0).float()
        else:
            kernel = self._get_circle_kernel(rr, work.device)
            hits = F.conv2d(work, kernel, padding=rr)
            out = (hits > 0).float()

        if erode:
            out = 1.0 - out

        return out.squeeze(0).squeeze(0) if squeeze_back else out

    def _mask_from_labels_lut(
        self, labels: torch.Tensor, classes: list[int]
    ) -> torch.Tensor:
        """Fast binary mask generation from labels using a Lookup Table."""
        lut = torch.zeros(19, device=labels.device, dtype=torch.float32)
        if classes:
            lut[torch.tensor(classes, device=labels.device, dtype=torch.long)] = 1.0
        # FM-08: clamp labels to valid LUT range to prevent out-of-bounds indexing
        labels_safe = labels.clamp(0, 18)
        return lut[labels_safe]

    def _build_upper_teeth_keep_mask(
        self,
        labels_swap: torch.Tensor,
        swap_restorecalc: torch.Tensor,
    ) -> torch.Tensor | None:
        """Builds a soft keep-mask for upper teeth based on brightness."""
        inner_swap = (labels_swap == 11).float()
        if inner_swap.sum() < 16:
            return None

        y_idx, _ = torch.where(inner_swap > 0.5)
        if y_idx.numel() == 0:
            return None

        y_lo, y_hi = torch.stack([y_idx.min(), y_idx.max()]).tolist()
        y_min = int(y_lo)
        y_max = int(y_hi)
        mouth_h = max(1, y_max - y_min + 1)

        H = labels_swap.shape[0]
        device = labels_swap.device
        y_grid = torch.arange(H, device=device).view(-1, 1)

        # Detect bright teeth core in top 35 % of inner-mouth.
        top_limit = y_min + int(max(2, mouth_h * 0.35))
        top_band = (y_grid <= top_limit).expand(H, labels_swap.shape[1])
        if swap_restorecalc.shape[-2:] != labels_swap.shape[-2:]:
            swap_restorecalc = v2.functional.resize(
                swap_restorecalc, list(labels_swap.shape[-2:]), antialias=True
            )
        bright_map = swap_restorecalc.float().div(255.0).mean(dim=0)
        keep_core = ((inner_swap > 0.5) & top_band & (bright_map >= 0.50)).float()
        if keep_core.sum() == 0:
            return None

        # Find the widest row in keep_core; hard-fill inner_swap upward from there
        # to close the dark gap between teeth surface and the cavity boundary.
        widest_row = int(keep_core.sum(dim=1).argmax().item())
        gap_fill = (
            (inner_swap > 0.5) & (y_grid < widest_row).expand_as(inner_swap)
        ).float()
        keep = torch.maximum(keep_core, gap_fill)

        # Dilate vertically ±2 rows to cover dark edge pixels at the bottom of
        # the teeth, then clip to inner_swap so we never bleed into tongue rows.
        keep = (
            F.max_pool2d(
                keep.unsqueeze(0).unsqueeze(0),
                kernel_size=(5, 1),
                stride=1,
                padding=(2, 0),
            )
            .squeeze(0)
            .squeeze(0)
        )
        keep = torch.minimum(keep, inner_swap)

        return keep

    @torch.no_grad()
    def build_original_face_occlusion_gate(
        self,
        labels_orig: torch.Tensor,
        dilate_px: int = 3,
        blur_radius: int = 2,
        mode: str = "conv",
    ) -> torch.Tensor | None:
        """Build a soft [512, 512] visible-face gate from original-frame FaceParser labels.

        Returns ``None`` if FaceParser detected < 2% visible face pixels (collapse
        guard so extreme profiles never blank out a swap).
        """
        orig_face = self._mask_from_labels_lut(
            labels_orig, self._ORIGINAL_FACE_SEMANTIC_CLASSES
        )
        if float(orig_face.mean().item()) < 0.02:
            return None

        gate = orig_face
        effective_dilate = max(-45, min(45, int(dilate_px)))
        if effective_dilate != 0:
            gate = self._dilate_binary(gate, effective_dilate, mode=mode)
        if int(blur_radius) > 0:
            radius = min(12, int(blur_radius))
            k_size = radius * 2 + 1
            sigma = (radius + 1) * 0.25
            gate = (
                v2.functional.gaussian_blur(
                    gate.unsqueeze(0).unsqueeze(0), [k_size, k_size], [sigma, sigma]
                )
                .squeeze()
                .clamp(0.0, 1.0)
            )
        return gate.clamp(0.0, 1.0)

    @torch.no_grad()
    def compute_semantic_occlusion_gate(
        self,
        original_face_512: torch.Tensor,
        target_shape: tuple[int, int],
        parameters: dict,
        control: dict | None = None,
        labels_orig: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute the [1, H, W] semantic visible-face gate from original-frame FaceParser labels.

        Returns ``(gate_mask, labels_orig)``. ``gate_mask`` is ``None`` if FaceParser
        collapsed (< 2% visible face pixels) so callers can safely leave masks unchanged.
        """
        if labels_orig is None:
            labels_orig = self._faceparser_labels(original_face_512)
        if labels_orig is None:
            return None, None

        blur_radius = max(
            2, min(12, int(parameters.get("OccluderXSegBlurSlider", 0) or 0))
        )
        size_slider = int(parameters.get("SemanticOcclusionGateSizeSlider", 0) or 0)
        dilate_px = 3 + size_slider * 2
        mode = (control or {}).get("DilatationTypeSelection", "conv")
        gate_512 = self.build_original_face_occlusion_gate(
            labels_orig, dilate_px=dilate_px, blur_radius=blur_radius, mode=mode
        )
        if gate_512 is None:
            return None, labels_orig

        gate_tensor = gate_512.unsqueeze(0)
        target_h, target_w = int(target_shape[0]), int(target_shape[1])
        if gate_tensor.shape[-2:] != (target_h, target_w):
            gate_tensor = v2.functional.resize(
                gate_tensor,
                [target_h, target_w],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=False,
            )
        target_device = device if device is not None else gate_tensor.device
        gate_tensor = gate_tensor.to(device=target_device, dtype=dtype).clamp(0.0, 1.0)
        return gate_tensor, labels_orig

    @torch.no_grad()
    def apply_semantic_occlusion_gate(
        self,
        swap_mask: torch.Tensor,
        original_face_512: torch.Tensor,
        parameters: dict,
        control: dict | None = None,
        labels_orig: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gate ``swap_mask`` using original-frame FaceParser semantic face classes.

        Blocks skin-colored occluders (shoulders, hands, arms) that can fool
        Occluder/XSeg while reusing already-computed ``labels_orig`` when available.
        """
        gate_tensor, labels_orig = self.compute_semantic_occlusion_gate(
            original_face_512,
            (int(swap_mask.shape[-2]), int(swap_mask.shape[-1])),
            parameters,
            control=control,
            labels_orig=labels_orig,
            device=swap_mask.device,
            dtype=swap_mask.dtype,
        )
        if gate_tensor is None:
            return swap_mask, labels_orig
        return swap_mask * gate_tensor, labels_orig

    @staticmethod
    def apply_xseg_confidence_threshold(
        raw_face_prob: torch.Tensor, threshold_pct: float = 10.0
    ) -> torch.Tensor:
        """Suppress low-confidence XSeg bleed with a continuous, monotonic ramp.

        Zeroes probabilities at or below ``threshold`` and smoothly ramps up to
        ``raw_face_prob`` over a 20% knee without ever amplifying pixels above XSeg's
        predicted probability. At the default ``10%``, matches legacy soft behavior
        for all visible face probabilities (>= 0.125) without hard discontinuities.
        """
        threshold = max(0.0, min(0.95, float(threshold_pct) / 100.0))
        if threshold <= 0.0:
            return raw_face_prob.clone()
        ramp_width = min(0.20, max(0.05, 1.0 - threshold))
        soft_ramp = torch.clamp((raw_face_prob - threshold) / ramp_width, 0.0, 1.0)
        return torch.minimum(raw_face_prob, soft_ramp)

    # --- Occluder & XSeg ---

    @staticmethod
    def _seg_guard_settings(parameters: dict | None) -> tuple[bool, float, float]:
        """
        Resolve the profile-safeguard settings from the UI, falling back to the module
        defaults when a key is absent. Disabled by default so normal XSeg / Occluder
        masks are never altered unless the user explicitly enables the safeguard.

        Min Face Area is a UI percentage; it is returned as a 0..1 fraction to match
        the mask mean it is compared against.
        """
        p = parameters or {}
        enabled = bool(p.get("SegGuardEnableToggle", False))
        min_yaw = float(p.get("SegGuardMinYawSlider", _SEG_GUARD_MIN_ABS_YAW))
        min_ratio = (
            float(
                p.get(
                    "SegGuardMinFaceRatioSlider",
                    _SEG_GUARD_MIN_FACE_RATIO * 100.0,
                )
            )
            / 100.0
        )
        return enabled, min_yaw, min_ratio

    @staticmethod
    def _seg_guard_weight(
        face_mask: torch.Tensor,
        yaw_deg: float | None,
        model: str,
        parameters: dict | None = None,
    ) -> float:
        """
        Compute a continuous [0.0, 1.0] rescue weight when a segmentation model
        collapses on an extreme head angle. Using a smooth ramp over both face area
        and head angle avoids frame-to-frame flickering when values hover near the
        thresholds.

        face_mask must be binarized with 1 = face, so mean() is a true area fraction.
        yaw_deg of None means the caller cannot supply a head angle; we then return 0.0,
        keeping the model's own output authoritative.

        The cheap host-side tests are checked first on purpose: frontal faces (the
        overwhelming majority of frames) never reach the .item() call and so never pay
        for a device sync.
        """
        enabled, min_yaw, min_ratio = FaceMasks._seg_guard_settings(parameters)

        if not enabled or min_ratio <= 0.0:
            return 0.0

        if yaw_deg is None or abs(yaw_deg) < min_yaw:
            return 0.0

        face_ratio = float(face_mask.mean().item())
        if face_ratio >= min_ratio:
            return 0.0

        ratio_span = max(min_ratio * 0.5, 1e-4)
        w_ratio = min(max((min_ratio - face_ratio) / ratio_span, 0.0), 1.0)
        if w_ratio >= 0.8 or _SEG_GUARD_YAW_RAMP_DEG <= 0.0:
            w_yaw = 1.0
        else:
            yaw_excess = max(0.0, abs(float(yaw_deg)) - min_yaw)
            w_yaw = min(1.0, 0.35 + 0.65 * (yaw_excess / _SEG_GUARD_YAW_RAMP_DEG))

        weight = round(w_yaw * w_ratio, 4)
        logger.debug(
            "%s safeguard active (weight=%.2f): face ratio %.3f < %.2f at yaw %.1f deg "
            "(min angle %.1f).",
            model,
            weight,
            face_ratio,
            min_ratio,
            yaw_deg,
            min_yaw,
        )
        return weight

    @staticmethod
    def _seg_model_degraded(
        face_mask: torch.Tensor,
        yaw_deg: float | None,
        model: str,
        parameters: dict | None = None,
    ) -> bool:
        """Boolean helper indicating whether the profile safeguard is active."""
        return FaceMasks._seg_guard_weight(face_mask, yaw_deg, model, parameters) > 0.0

    @torch.no_grad()
    def apply_occlusion(
        self,
        img: torch.Tensor,
        amount: float,
        parameters: dict | None = None,
        original_face_512: torch.Tensor | None = None,
        yaw_deg: float | None = None,
    ) -> torch.Tensor:
        """
        Runs the Occluder model to mask out obstacles (hands, microphones, etc.).
        Includes logic to protect the inner mouth (tongue/teeth) from being occluded.

        If the model collapses on an extreme profile (see _seg_model_degraded) it is
        bypassed and a full clear mask (1.0) is returned, so the swap is still applied
        instead of silently vanishing. Pass yaw_deg to enable that guard.
        """
        img = torch.div(
            img.to(dtype=torch.float32, device=self.models_processor.device), 255
        )
        img = torch.unsqueeze(img, 0).contiguous()

        # Output initialisation
        outpred = torch.ones(
            (256, 256), dtype=torch.float32, device=self.models_processor.device
        ).contiguous()

        self.run_occluder(img, outpred)

        outpred = torch.squeeze(outpred)
        # Binarize: True(1) = Face, False(0) = Occlusion
        outpred_binary = (outpred > 0).type(torch.float32)

        guard_weight = self._seg_guard_weight(
            outpred_binary, yaw_deg, "Occluder", parameters
        )
        if guard_weight >= 1.0:
            return torch.ones_like(outpred_binary).unsqueeze(0)

        outpred = torch.unsqueeze(outpred_binary, 0)

        # --- TONGUE PRIORITY LOGIC ---
        # Ensures that objects inside the mouth (tongue, smoke) are not masked out
        # if the user enabled "OccluderTonguePriority".
        protected_mouth_region = None

        if (
            parameters is not None
            and parameters.get("OccluderTonguePriorityToggle", False)
            and original_face_512 is not None
        ):
            # 1. Get FaceParser labels for original face
            labels = self._faceparser_labels(original_face_512)

            # 2. Extract Inner Mouth (Class 11)
            mouth_mask = self._mask_from_labels_lut(labels, [11])

            # 3. Resize to 256x256 to match occluder
            mouth_mask_input = mouth_mask.unsqueeze(0).unsqueeze(0)
            mouth_mask_256 = F.interpolate(
                mouth_mask_input, size=(256, 256), mode="nearest"
            ).squeeze(0)

            # 4. Identify "Obstacle in Mouth"
            protected_mouth_region = (outpred < 0.5) * (mouth_mask_256 > 0.5)

        # Standard Morphology (Size Slider)
        if amount > 0:
            kernel_key = ("3x3", str(outpred.device))
            with self._kernel_cache_lock:
                if kernel_key not in self._kernel_cache:
                    self._kernel_cache[kernel_key] = torch.ones(
                        (1, 1, 3, 3),
                        dtype=torch.float32,
                        device=outpred.device,
                    )
                kernel = self._kernel_cache[kernel_key]

            for _ in range(int(amount)):
                outpred = torch.nn.functional.conv2d(outpred, kernel, padding=(1, 1))
                outpred = torch.clamp(outpred, 0, 1)

            outpred = torch.squeeze(outpred)

        if amount < 0:
            outpred = torch.neg(outpred)
            outpred = torch.add(outpred, 1)
            kernel = torch.ones(
                (1, 1, 3, 3), dtype=torch.float32, device=self.models_processor.device
            )

            for _ in range(int(-amount)):
                outpred = torch.nn.functional.conv2d(outpred, kernel, padding=(1, 1))
                outpred = torch.clamp(outpred, 0, 1)

            outpred = torch.squeeze(outpred)
            outpred = torch.neg(outpred)
            outpred = torch.add(outpred, 1)

        outpred = torch.reshape(outpred, (1, 256, 256))

        # --- RESTORE PROTECTED REGION ---
        if protected_mouth_region is not None:
            # Explicit float cast to avoid boolean subtraction error
            outpred = outpred * (1.0 - protected_mouth_region.float())

        if guard_weight > 0.0:
            outpred = outpred + guard_weight * (1.0 - outpred)

        return outpred

    def run_occluder(self, image, output):
        model_name = "Occluder"
        ort_session = self.models_processor.models.get(model_name)

        if not ort_session:
            ort_session = self.models_processor.load_model(model_name)
        if ort_session and model_name not in self.active_models:
            with self.models_processor.model_lock:
                self.active_models.add(model_name)

        # FM-01: guard against None model
        if not ort_session:
            return

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="img",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 1, 256, 256),
            buffer_ptr=output.data_ptr(),
        )

        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            self.function_worker.run_ort_with_iobinding(ort_session, io_binding)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    @torch.no_grad()
    def apply_dfl_xseg(
        self,
        img: torch.Tensor,
        amount: float,
        mouth: torch.Tensor | int | float,
        parameters: dict,
        inner_mouth_mask: torch.Tensor | None = None,
        yaw_deg: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Runs DFL XSeg and returns (mask, calc, calc_dilated, mask_noFP), all inverted
        so 0 = Face and 1 = Background/Obstacle.

        Pass yaw_deg to enable the profile-collapse bypass described on
        _SEG_GUARD_MIN_ABS_YAW.
        """
        import cv2

        # FM-07: use .get() for all parameter accesses to avoid KeyError
        amount2 = -parameters.get("DFLXSeg2SizeSlider", 0)
        amount_calc = -parameters.get("BackgroundParserTextureSlider", 0)

        # Check if obstacle protection is enabled
        exclude_obstacles = parameters.get("XSegExcludeInnerObstaclesToggle", False)

        img = img.to(dtype=torch.float32, device=self.models_processor.device)
        img = torch.div(img, 255)
        img = torch.unsqueeze(img, 0).contiguous()
        outpred = torch.ones(
            (256, 256), dtype=torch.float32, device=self.models_processor.device
        ).contiguous()

        self.run_dfl_xseg(img, outpred)

        outpred = torch.clamp(outpred, min=0.0, max=1.0)

        # Measure profile collapse on the raw XSeg output BEFORE applying the user's
        # confidence threshold so raising the threshold never falsely triggers SegGuard.
        guard_weight = self._seg_guard_weight(
            (outpred > 0.5).type(torch.float32), yaw_deg, "DFL XSeg", parameters
        )

        # Suppress low-confidence XSeg occlusion bleed before dilation/inversion
        threshold_pct = float(parameters.get("DFLXSegThresholdSlider", 10))
        outpred = self.apply_xseg_confidence_threshold(outpred, threshold_pct)

        if guard_weight > 0.0:
            fallback_face = (
                self.soft_oval_mask(
                    256,
                    256,
                    center=(128, 128),
                    radius_x=88,
                    radius_y=108,
                    feather_radius=20,
                )
                .to(device=outpred.device, dtype=outpred.dtype)
                .squeeze()
            )
            outpred = torch.maximum(outpred, fallback_face * guard_weight)

        # Invert: Face becomes 0, Background/Obstacles become 1
        outpred = 1.0 - outpred
        outpred = torch.unsqueeze(outpred, 0).type(torch.float32)

        blur_amount = int(parameters.get("OccluderXSegBlurSlider", 0) or 0)
        blur_amount2 = int(parameters.get("XSeg2BlurSlider", 0) or 0)
        has_mouth_override = isinstance(mouth, torch.Tensor) or float(mouth) > 0.01
        need_mouth_xseg = has_mouth_override and (
            amount2 != amount or blur_amount2 != blur_amount
        )

        outpred2 = outpred.clone() if need_mouth_xseg else None

        # --- HPC OPTIMIZATION: Hybrid Smart Face Expansion ---
        needs_smart_expand_1 = (amount < 0) and exclude_obstacles
        needs_smart_expand_2 = need_mouth_xseg and (amount2 < 0) and exclude_obstacles

        true_obstacles = None
        if needs_smart_expand_1 or needs_smart_expand_2:
            # Re-invert temporarily to find the solid face contour (Face=1)
            face_mask = 1.0 - outpred

            # HPC OPTIMIZATION: Cast to 8-bit integer BEFORE transferring over PCIe to the CPU.
            # This reduces the VRAM-to-RAM transfer payload by 75%.
            mask_np_uint8 = (face_mask.squeeze() * 255).to(torch.uint8).cpu().numpy()

            contours, _ = cv2.findContours(
                mask_np_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            hull_mask_np = mask_np_uint8.copy()
            if len(contours) > 0:
                largest_contour = max(contours, key=cv2.contourArea)
                hull = cv2.convexHull(largest_contour)
                cv2.drawContours(hull_mask_np, [hull], -1, 255, thickness=cv2.FILLED)

            # Obstacles are the gaps exactly inside the face hull
            raw_obstacles_np = cv2.bitwise_and(
                hull_mask_np, cv2.bitwise_not(mask_np_uint8)
            )

            # Use morphological opening to remove thin boundary slivers (1-3px)
            kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            true_obstacles_np = cv2.morphologyEx(
                raw_obstacles_np, cv2.MORPH_OPEN, kernel_morph
            )

            # HPC OPTIMIZATION: Use non_blocking=True for the return transfer to allow
            # the CUDA stream to continue queuing operations if possible.
            true_obstacles = (
                torch.from_numpy(true_obstacles_np).to(
                    device=outpred.device, dtype=torch.float32, non_blocking=True
                )
                / 255.0
            )
            true_obstacles = true_obstacles.unsqueeze(0)

        # ---------- AMOUNT PROCESSING ----------
        if amount > 0:
            # Slider is Negative -> Shrink Face (Expand Background=1)
            r = int(amount)
            k = 2 * r + 1
            outpred = F.max_pool2d(outpred, kernel_size=k, stride=1, padding=r)
            outpred = outpred.clamp(0.0, 1.0)

        elif amount < 0:
            # Slider is Positive -> Expand Face
            r = int(-amount)
            k = 2 * r + 1

            if exclude_obstacles and true_obstacles is not None:
                # Shield only grows at 50% of the face expansion rate.
                shield_r = max(1, r // 2)
                shield_k = 2 * shield_r + 1

                face_mask = 1.0 - outpred
                dilated_face = F.max_pool2d(
                    face_mask, kernel_size=k, stride=1, padding=r
                )
                shield = F.max_pool2d(
                    true_obstacles, kernel_size=shield_k, stride=1, padding=shield_r
                )

                expanded_safe = torch.clamp(dilated_face - shield, 0.0, 1.0)
                final_face = torch.maximum(face_mask, expanded_safe)

                outpred = 1.0 - final_face
                outpred = outpred.clamp(0.0, 1.0)
            else:
                outpred = 1.0 - outpred
                outpred = F.max_pool2d(outpred, kernel_size=k, stride=1, padding=r)
                outpred = 1.0 - outpred
                outpred = outpred.clamp(0.0, 1.0)

        # Derive calculation masks AFTER size processing, but BEFORE blur.
        # This ensures color stats never sample excluded background pixels.
        outpred_calc = torch.where(outpred < 0.5, 0.0, 1.0).float()
        outpred_calc_dill = outpred_calc.clone()
        if blur_amount > 0:
            k_size = blur_amount * 2 + 1
            sigma = (blur_amount + 1) * 0.2
            outpred = v2.functional.gaussian_blur(
                outpred, [k_size, k_size], [sigma, sigma]
            )

        outpred_noFP = outpred.clone()

        # ---------- AMOUNT2 PROCESSING (Mouth XSeg Override) ----------
        if need_mouth_xseg and outpred2 is not None:
            if amount2 > 0:
                # Slider2 is Negative -> Shrink Face
                r2 = int(amount2)
                k2 = 2 * r2 + 1
                outpred2 = F.max_pool2d(outpred2, kernel_size=k2, stride=1, padding=r2)
                outpred2 = outpred2.clamp(0.0, 1.0)

            elif amount2 < 0:
                # Slider2 is Positive -> Expand Face
                r2 = int(-amount2)
                k2 = 2 * r2 + 1

                if exclude_obstacles and true_obstacles is not None:
                    shield_r2 = max(1, r2 // 2)
                    shield_k2 = 2 * shield_r2 + 1

                    face_mask2 = 1.0 - outpred2
                    dilated_face2 = F.max_pool2d(
                        face_mask2, kernel_size=k2, stride=1, padding=r2
                    )
                    shield2 = F.max_pool2d(
                        true_obstacles,
                        kernel_size=shield_k2,
                        stride=1,
                        padding=shield_r2,
                    )

                    expanded_safe2 = torch.clamp(dilated_face2 - shield2, 0.0, 1.0)
                    final_face2 = torch.maximum(face_mask2, expanded_safe2)

                    outpred2 = 1.0 - final_face2
                    outpred2 = outpred2.clamp(0.0, 1.0)
                else:
                    outpred2 = 1.0 - outpred2
                    outpred2 = F.max_pool2d(
                        outpred2, kernel_size=k2, stride=1, padding=r2
                    )
                    outpred2 = 1.0 - outpred2
                    outpred2 = outpred2.clamp(0.0, 1.0)

            if blur_amount2 > 0:
                # OPTIMIZED: Zero-overhead functional blur
                k_size2 = blur_amount2 * 2 + 1
                sigma2 = (blur_amount2 + 1) * 0.2
                outpred2 = v2.functional.gaussian_blur(
                    outpred2, [k_size2, k_size2], [sigma2, sigma2]
                )

            # Issue #199: Feather the mouth transition mask and alpha-blend instead
            # of hard boolean slicing (which left a sharp seam at mouth > 0.01).
            if isinstance(mouth, torch.Tensor):
                mouth_alpha = (mouth > 0.01).to(
                    dtype=outpred.dtype, device=outpred.device
                )
                if blur_amount2 > 0:
                    k_m = blur_amount2 * 2 + 1
                    s_m = (blur_amount2 + 1) * 0.2
                    mouth_alpha = v2.functional.gaussian_blur(
                        mouth_alpha, [k_m, k_m], [s_m, s_m]
                    ).clamp(0.0, 1.0)
                outpred = torch.lerp(outpred, outpred2, mouth_alpha)
            elif mouth > 0.01:
                outpred = outpred2

        outpred = torch.reshape(outpred, (1, 256, 256))

        if inner_mouth_mask is not None:
            # Mouth mask protection
            outpred = outpred * (1.0 - inner_mouth_mask)
            if outpred_noFP.dim() == 2:
                outpred_noFP = outpred_noFP.unsqueeze(0)
            outpred_noFP = outpred_noFP * (1.0 - inner_mouth_mask)

        # Background exclusion (applies size adjustment and/or BG blur independently)
        if parameters.get("BgExcludeEnableToggle", False):
            bg_blur = int(parameters.get("BGExcludeBlurAmountSlider", 0) or 0)
            if amount_calc > 0:
                r2 = int(amount_calc)
                k2 = 2 * r2 + 1
                outpred_calc_dill = F.max_pool2d(
                    outpred_calc_dill, kernel_size=k2, stride=1, padding=r2
                )
                outpred_calc_dill = outpred_calc_dill.clamp(0.0, 1.0)
                if bg_blur > 0:
                    k_bg = bg_blur * 2 + 1
                    s_bg = (bg_blur + 1) * 0.2
                    outpred_calc_dill = v2.functional.gaussian_blur(
                        outpred_calc_dill.type(torch.float32),
                        [k_bg, k_bg],
                        [s_bg, s_bg],
                    )
                outpred_calc_dill = outpred_calc_dill.clamp(0.0, 1.0)
            elif amount_calc < 0:
                r2 = int(-amount_calc)
                k2 = 2 * r2 + 1
                outpred_calc_dill = 1.0 - outpred_calc_dill
                outpred_calc_dill = F.max_pool2d(
                    outpred_calc_dill, kernel_size=k2, stride=1, padding=r2
                )
                outpred_calc_dill = 1.0 - outpred_calc_dill
                if bg_blur > 0:
                    orig = outpred_calc_dill.clone()
                    k_bg = bg_blur * 2 + 1
                    s_bg = (bg_blur + 1) * 0.2
                    outpred_calc_dill = v2.functional.gaussian_blur(
                        outpred_calc_dill.type(torch.float32),
                        [k_bg, k_bg],
                        [s_bg, s_bg],
                    )
                    outpred_calc_dill = torch.max(outpred_calc_dill, orig)
                outpred_calc_dill = outpred_calc_dill.clamp(0.0, 1.0)
            elif bg_blur > 0:
                k_bg = bg_blur * 2 + 1
                s_bg = (bg_blur + 1) * 0.2
                outpred_calc_dill = v2.functional.gaussian_blur(
                    outpred_calc_dill.type(torch.float32),
                    [k_bg, k_bg],
                    [s_bg, s_bg],
                ).clamp(0.0, 1.0)

        return outpred, outpred_calc, outpred_calc_dill, outpred_noFP

    def run_dfl_xseg(self, image, output):
        model_name = "XSeg"
        ort_session = self.models_processor.models.get(model_name)
        if not ort_session:
            ort_session = self.models_processor.load_model(model_name)
        if ort_session and model_name not in self.active_models:
            with self.models_processor.model_lock:
                self.active_models.add(model_name)

        if not ort_session:
            return

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="in_face:0",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=image.size(),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="out_mask:0",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 1, 256, 256),
            buffer_ptr=output.data_ptr(),
        )

        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            self.function_worker.run_ort_with_iobinding(ort_session, io_binding)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    def run_onnx(
        self, image_tensor: torch.Tensor, output_tensor: torch.Tensor, model_key: str
    ) -> torch.Tensor:
        sess = self.models_processor.models.get(model_key)
        if sess is None:
            sess = self.models_processor.load_model(model_key)
        if sess is not None and model_key not in self.active_models:
            with self.models_processor.model_lock:
                self.active_models.add(model_key)

        # FM-02: guard against None model
        if sess is None:
            return output_tensor

        image_tensor = image_tensor.contiguous()
        io_binding = sess.io_binding()

        # FM-02: use dynamic node names instead of hardcoded "input" / "features"
        input_name = sess.get_inputs()[0].name
        output_name = sess.get_outputs()[0].name

        io_binding.bind_input(
            name=input_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=image_tensor.shape,
            buffer_ptr=image_tensor.data_ptr(),
        )
        io_binding.bind_output(
            name=output_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=output_tensor.shape,
            buffer_ptr=output_tensor.data_ptr(),
        )

        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_key)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_key}\n\nThis may take several minutes.",
            )

        try:
            self.function_worker.run_ort_with_iobinding(sess, io_binding)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

        return output_tensor

    def run_CLIPs(self, img, CLIPText, CLIPAmount):
        device = img.device
        clip_mask = torch.ones((352, 352), device=device)

        # OPTIMIZED: Direct functional tensor operations (no Compose CPU overhead)
        img_float = img.float() / 255.0
        CLIPimg = v2.functional.resize(img_float, [352, 352], antialias=True)
        CLIPimg = v2.functional.normalize(
            CLIPimg, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        CLIPimg = CLIPimg.unsqueeze(0).contiguous().to(device)

        prompts: list[str] = (
            [p.strip() for p in str(CLIPText).split(",") if p.strip()]
            if CLIPText
            else []
        )
        if not prompts:
            return torch.ones((1, 512, 512), dtype=torch.float32, device=device)

        # Hold _clip_load_lock across load/device-check AND forward pass so
        # concurrent unload_clip_session() cannot swap clip_session -> [] mid-run
        # and multi-worker CLIPSeg inference stays thread-safe.
        preds = None
        with self._clip_load_lock:
            session = self.models_processor.clip_session
            if not session:
                session = CLIPDensePredT(
                    version="ViT-B/16", reduce_dim=64, complex_trans_conv=True
                )
                session.eval()
                session.load_state_dict(
                    torch.load(
                        f"{models_dir}/rd64-uni-refined.pth",
                        map_location="cpu",
                        weights_only=True,
                    ),
                    strict=False,
                )
                session.to(device)
                self.models_processor.clip_session = session
            else:
                first_param = next(session.parameters(), None)
                if first_param is not None and first_param.device != device:
                    session.to(device)

            with torch.no_grad():
                preds = session(CLIPimg, prompts)[0]

        if preds is not None:
            clip_mask = 1 - torch.sigmoid(preds[0][0])
            for i in range(len(prompts) - 1):
                clip_mask *= 1 - torch.sigmoid(preds[i + 1][0])

            thresh = CLIPAmount / 100.0
            clip_mask = (clip_mask > thresh).float()

        return clip_mask.unsqueeze(0).to(device)

    # --- Restoration Helpers (Eyes/Mouth) ---

    def soft_oval_mask(
        self,
        height,
        width,
        center,
        radius_x,
        radius_y,
        feather_radius=None,
        device=None,
    ):
        rx = max(int(radius_x), 1)
        ry = max(int(radius_y), 1)
        if feather_radius is None:
            feather_radius = max(rx, ry) // 2
        fr = max(int(feather_radius), 1)

        # FM-09: include device in the cache key and create tensors on the correct device
        _device = device if device is not None else self.models_processor.device
        cache_key = (height, width, str(_device))

        # Thread-safe bounded LRU read and write
        with self._meshgrid_cache_lock:
            if cache_key in self._meshgrid_cache:
                self._meshgrid_cache.move_to_end(cache_key)
                y, x = self._meshgrid_cache[cache_key]
            else:
                y, x = torch.meshgrid(
                    torch.arange(height, device=_device),
                    torch.arange(width, device=_device),
                    indexing="ij",
                )
                self._meshgrid_cache[cache_key] = (y, x)
                if len(self._meshgrid_cache) > self._meshgrid_cache_max_size:
                    self._meshgrid_cache.popitem(last=False)

        normalized_distance = torch.sqrt(
            ((x - center[0]) / rx) ** 2 + ((y - center[1]) / ry) ** 2
        )
        mask = torch.clamp((1 - normalized_distance) * (rx / fr), 0, 1)
        return mask

    @torch.no_grad()
    def restore_mouth(
        self,
        img_orig,
        img_swap,
        kpss_orig,
        blend_alpha=0.5,
        feather_radius=10,
        size_factor=0.5,
        radius_factor_x=1.0,
        radius_factor_y=1.0,
        x_offset=0,
        y_offset=0,
    ):
        left_mouth = np.array([int(val) for val in kpss_orig[3]])
        right_mouth = np.array([int(val) for val in kpss_orig[4]])

        mouth_center = (left_mouth + right_mouth) // 2
        mouth_base_radius = int(np.linalg.norm(left_mouth - right_mouth) * size_factor)

        radius_x = int(mouth_base_radius * radius_factor_x)
        radius_y = int(mouth_base_radius * radius_factor_y)

        mouth_center[0] += x_offset
        mouth_center[1] += y_offset

        ymin = max(0, mouth_center[1] - radius_y)
        ymax = min(img_orig.size(1), mouth_center[1] + radius_y)
        xmin = max(0, mouth_center[0] - radius_x)
        xmax = min(img_orig.size(2), mouth_center[0] + radius_x)

        if ymax <= ymin or xmax <= xmin:
            return img_swap

        mouth_region_orig = img_orig[:, ymin:ymax, xmin:xmax]
        mouth_mask = self.soft_oval_mask(
            ymax - ymin,
            xmax - xmin,
            (mouth_center[0] - xmin, mouth_center[1] - ymin),
            radius_x,
            radius_y,
            feather_radius,
        ).to(img_orig.device)

        target_ymin = ymin
        target_ymax = ymin + mouth_region_orig.size(1)
        target_xmin = xmin
        target_xmax = xmin + mouth_region_orig.size(2)

        img_swap_mouth = img_swap[:, target_ymin:target_ymax, target_xmin:target_xmax]
        blended_mouth = (
            blend_alpha * img_swap_mouth + (1 - blend_alpha) * mouth_region_orig
        )

        img_swap[:, target_ymin:target_ymax, target_xmin:target_xmax] = (
            mouth_mask * blended_mouth + (1 - mouth_mask) * img_swap_mouth
        )
        return img_swap

    @torch.no_grad()
    def restore_eyes(
        self,
        img_orig,
        img_swap,
        kpss_orig,
        blend_alpha=0.5,
        feather_radius=10,
        size_factor=3.5,
        radius_factor_x=1.0,
        radius_factor_y=1.0,
        x_offset=0,
        y_offset=0,
        eye_spacing_offset=0,
    ):
        left_eye = np.array([int(val) for val in kpss_orig[0]])
        right_eye = np.array([int(val) for val in kpss_orig[1]])

        left_eye[0] += x_offset
        right_eye[0] += x_offset
        left_eye[1] += y_offset
        right_eye[1] += y_offset

        eye_distance = np.linalg.norm(left_eye - right_eye)
        base_eye_radius = int(eye_distance / size_factor)

        radius_x = int(base_eye_radius * radius_factor_x)
        radius_y = int(base_eye_radius * radius_factor_y)

        left_eye[0] += eye_spacing_offset
        right_eye[0] -= eye_spacing_offset

        def extract_and_blend_eye(
            eye_center,
            radius_x,
            radius_y,
            img_orig,
            img_swap,
            blend_alpha,
            feather_radius,
        ):
            ymin = max(0, eye_center[1] - radius_y)
            ymax = min(img_orig.size(1), eye_center[1] + radius_y)
            xmin = max(0, eye_center[0] - radius_x)
            xmax = min(img_orig.size(2), eye_center[0] + radius_x)

            if ymax <= ymin or xmax <= xmin:
                return

            eye_region_orig = img_orig[:, ymin:ymax, xmin:xmax]
            eye_mask = self.soft_oval_mask(
                ymax - ymin,
                xmax - xmin,
                (eye_center[0] - xmin, eye_center[1] - ymin),
                radius_x,
                radius_y,
                feather_radius,
            ).to(img_orig.device)

            target_ymin = ymin
            target_ymax = ymin + eye_region_orig.size(1)
            target_xmin = xmin
            target_xmax = xmin + eye_region_orig.size(2)

            img_swap_eye = img_swap[:, target_ymin:target_ymax, target_xmin:target_xmax]
            blended_eye = (
                blend_alpha * img_swap_eye + (1 - blend_alpha) * eye_region_orig
            )

            img_swap[:, target_ymin:target_ymax, target_xmin:target_xmax] = (
                eye_mask * blended_eye + (1 - eye_mask) * img_swap_eye
            )

        extract_and_blend_eye(
            left_eye,
            radius_x,
            radius_y,
            img_orig,
            img_swap,
            blend_alpha,
            feather_radius,
        )
        extract_and_blend_eye(
            right_eye,
            radius_x,
            radius_y,
            img_orig,
            img_swap,
            blend_alpha,
            feather_radius,
        )

        return img_swap

    # --- Difference & Perceptual Loss ---

    @torch.no_grad()
    def apply_vgg_mask_simple(
        self,
        swapped_face: torch.Tensor,  # [3,512,512] uint8
        original_face: torch.Tensor,  # [3,512,512] uint8
        swap_mask_128: torch.Tensor,  # [1,128,128] float mask (0..1)
        center_pct: float,  # 0..100, e.g. parameters['VGGMaskThresholdSlider']
        softness_pct: float,  # 0..100, e.g. parameters['VGGMaskSoftnessSlider']
        feature_layer: str = "combo_relu3_3_relu3_1",
        mode: str = "smooth",  # 'smooth' (smoothstep) or 'linear'
    ):
        """
        Returns:
          mask_vgg: [1,512,512] float 0..1 (soft difference mask)
          diff_norm_texture: [1,128,128] float 0..1 (normalized raw difference in 128 resolution)
        """
        # 1) Get raw difference via existing ONNX pipeline in 128x128 (without mapping).
        #    We use apply_perceptual_diff_onnx in pass-through mode (ExcludeVGGMaskEnableToggle=False),
        #    and ignore the complex threshold parameters (they are replaced below).
        dummy_lower = 0.0
        dummy_upper = 1.0
        dummy_upper_v = 1.0
        dummy_middle_v = 0.5

        diff_mapped_128, diff_norm_128 = self.apply_perceptual_diff_onnx(
            swapped_face,
            original_face,
            swap_mask_128,
            dummy_lower,
            0.0,
            dummy_upper,
            dummy_upper_v,
            dummy_middle_v,
            feature_layer,
            ExcludeVGGMaskEnableToggle=False,
        )
        # diff_norm_128: [1,128,128] in [0..1]
        d = diff_mapped_128.squeeze(0)  # [128,128]

        # 2) Two-slider-Mapping -> lower/upper threshold derived from (center, softness)
        center = float(center_pct) / 100.0  # 0..1
        softness = float(softness_pct) / 100.0  # 0..1

        # Width of the transition band (practical values):
        #  - Min width 0.04, Max width 0.40
        band = 0.04 + 0.36 * softness
        lo = max(0.0, center - band * 0.5)
        hi = min(1.0, center + band * 0.5)

        # 3) Curve Shape
        x = (d - lo) / max(1e-6, (hi - lo))
        x = x.clamp(0.0, 1.0)
        if mode == "smooth":
            # Smoothstep
            x = x * x * (3.0 - 2.0 * x)
        # else: 'linear' -> x remains linear

        # 4) Upscale to 512x512 (bilinear)
        x_512 = torch.nn.functional.interpolate(
            x.unsqueeze(0).unsqueeze(0),
            size=(512, 512),
            mode="bilinear",
            align_corners=True,
        ).squeeze(0)

        return x_512.clamp(0, 1), diff_norm_128

    @torch.no_grad()
    def apply_perceptual_diff_onnx(
        self,
        swapped_face: torch.Tensor,
        original_face: torch.Tensor,
        swap_mask: torch.Tensor,
        lower_thresh: float,
        lower_value: float,
        upper_thresh: float,
        upper_value: float,
        middle_value: float,
        feature_layer: str,
        ExcludeVGGMaskEnableToggle: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates perceptual difference using VGG features (ONNX).
        Returns both the mapped mask and the raw normalized difference texture.
        """
        feature_shapes = {
            "combo_relu3_3_relu3_1": (1, 512, 128, 128),
        }

        model_key = feature_layer
        sess = self.models_processor.models.get(model_key)
        if sess is None:
            sess = self.models_processor.load_model(model_key)
        if sess is not None and model_key not in self.active_models:
            with self.models_processor.model_lock:
                self.active_models.add(model_key)

        shape = feature_shapes[feature_layer]
        if sess is None:
            zeros = torch.zeros(
                (1, shape[2], shape[3]),
                dtype=torch.float32,
                device=swapped_face.device,
            )
            return zeros, zeros.clone()

        def preprocess(img: torch.Tensor) -> torch.Tensor:
            img = img.clone().float() / 255.0
            mean = _VGG_MEAN.to(img.device)
            std = _VGG_STD.to(img.device)
            return ((img - mean) / std).unsqueeze(0).contiguous()

        swapped = preprocess(swapped_face)
        original = preprocess(original_face)

        outpred = torch.empty(shape, dtype=torch.float32, device=swapped.device)
        outpred2 = torch.empty_like(outpred)

        swapped_feat = self.run_onnx(swapped, outpred, model_key)
        original_feat = self.run_onnx(original, outpred2, model_key)

        diff_map = torch.abs(swapped_feat - original_feat).mean(dim=1)[0]
        diff_map = diff_map * swap_mask.squeeze(0)

        # OPTIMIZED: Deterministic strided slicing instead of random sampling.
        # Eliminates CUDA RNG initialization overhead and prevents temporal mask flickering.
        sample = diff_map.view(-1)[::10]
        diff_max = torch.quantile(sample, 0.99)
        diff_map = torch.clamp(diff_map, max=diff_max)

        diff_min, diff_max = diff_map.amin(), diff_map.amax()
        diff_norm = (diff_map - diff_min) / (diff_max - diff_min + 1e-6)

        diff_norm_texture = diff_norm.clone()

        if ExcludeVGGMaskEnableToggle:
            eps = 1e-6
            inv_lower = 1.0 / max(lower_thresh, eps)
            inv_mid = 1.0 / max((upper_thresh - lower_thresh), eps)
            inv_high = 1.0 / max((1.0 - upper_thresh), eps)

            res_low = lower_value + diff_norm * inv_lower * (middle_value - lower_value)
            res_mid = middle_value + (diff_norm - lower_thresh) * inv_mid * (
                upper_value - middle_value
            )
            res_high = upper_value + (diff_norm - upper_thresh) * inv_high * (
                1.0 - upper_value
            )

            result = torch.where(
                diff_norm < lower_thresh,
                res_low,
                torch.where(diff_norm > upper_thresh, res_high, res_mid),
            )
        else:
            result = diff_norm

        return result.unsqueeze(0), diff_norm_texture.unsqueeze(0)
