import threading
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from app.helpers.vr_geometry import VRGeometry
from app.processors.utils import faceutil

# Assuming Equirec2Perspec_vr and Perspec2Equirec_vr are in app.processors.external
from app.processors.external.Equirec2Perspec_vr import (
    Equirectangular as E2P_Equirectangular,
)
from app.processors.external.Perspec2Equirec_vr import Perspective as P2E_Perspective

# P2E-CACHE-02: module-level feathered-mask cache — persists across worker instances so
# both pool workers (recording) and single-frame workers (scrubbing) benefit.
# Cache hit skips _apply_feathering (max_pool2d + GaussianBlur on the full H×W equirect).
# Key: (theta, phi, fov, is_left_eye, orig_height, orig_width) — purely geometric.
# CPU RAM cost: (1, H, W) float32 ≈ 8 MB at 1080p, 30 MB at 4K.  Max 8 entries.
# Kept at 8 (not 16) to limit CPU RAM pressure: 8×30 MB = 240 MB vs 16×30 MB = 480 MB at 4K.
# Thread-safe: _FEATHERED_MASK_CACHE_LOCK guards all read-modify-write sequences so
# concurrent pool workers cannot race on eviction (KeyError on move_to_end).
# NOTE: .cpu() transfer happens OUTSIDE the lock to avoid holding the lock during the
# slow GPU→CPU copy (~30 MB per entry) which would block all 8 pool workers.
_FEATHERED_MASK_CACHE: OrderedDict = OrderedDict()
_FEATHERED_MASK_CACHE_MAX = 8
_FEATHERED_MASK_CACHE_MAX_BYTES = 384 * 1024 * 1024  # 384 MiB soft VRAM budget (MEM-03)
_FEATHERED_MASK_CACHE_LOCK = threading.Lock()


def _feathered_entry_nbytes(entry) -> int:
    tensor = entry[0] if entry else None
    if isinstance(tensor, torch.Tensor):
        return tensor.element_size() * tensor.nelement()
    return 0


def clear_feathered_mask_cache() -> None:
    """Release all cached feathered VR stitch masks.

    Called by VideoProcessor.join_and_clear_threads() between jobs to prevent
    CPU RAM accumulation from large equirect-resolution float tensors.
    """
    with _FEATHERED_MASK_CACHE_LOCK:
        _FEATHERED_MASK_CACHE.clear()


# Define Sobel kernels once at the module level
_SOBEL_X_KERNEL = torch.tensor(
    [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
).reshape(1, 1, 3, 3)
_SOBEL_Y_KERNEL = torch.tensor(
    [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
).reshape(1, 1, 3, 3)


def _get_sobel_kernels(device):
    """Moves the pre-defined Sobel kernels to the specified device."""
    return _SOBEL_X_KERNEL.to(device), _SOBEL_Y_KERNEL.to(device)


class EquirectangularConverter:
    def __init__(
        self,
        equirect_image_data_rgb_uint8: np.ndarray | torch.Tensor,
        device: torch.device,
        geometry: VRGeometry | None = None,
        copy_tensor: bool = True,
    ):
        """
        Initializes with equirectangular image data.
        :param equirect_image_data_rgb_uint8: NumPy array (H, W, C) or Torch tensor (C, H, W) in RGB, uint8 format.
        :param device: PyTorch device to use.
        :param geometry: how the frame's pixels map to directions.  Defaults to the
            historical VR180 side-by-side assumption (each eye 180°, whole frame a
            360°×180° equirect).
        :param copy_tensor: when False and input is already a Torch tensor on ``device``,
            avoids cloning the full 8K equirect tensor (~100 MB VRAM).
        """

        self.device = device
        if isinstance(equirect_image_data_rgb_uint8, torch.Tensor):
            base_t = equirect_image_data_rgb_uint8.to(self.device).contiguous()
            self.equirect_tensor_cxhxw_rgb_uint8 = (
                base_t.clone() if copy_tensor else base_t
            )
        else:
            # Convert NumPy HWC RGB to Torch CHW RGB tensor on GPU
            self.equirect_tensor_cxhxw_rgb_uint8 = (
                torch.from_numpy(equirect_image_data_rgb_uint8)
                .permute(2, 0, 1)
                .to(self.device)
            )

        self.channels, self.height, self.width = (
            self.equirect_tensor_cxhxw_rgb_uint8.shape
        )
        self.geometry = geometry or VRGeometry(
            frame_height=self.height, frame_width=self.width
        )
        self.e2p_instance = E2P_Equirectangular(self.equirect_tensor_cxhxw_rgb_uint8)

    def update_frame(self, equirect_tensor_cxhxw_rgb_uint8: torch.Tensor) -> None:
        """Zero-copy frame reference update for cached worker converters."""
        if equirect_tensor_cxhxw_rgb_uint8.shape != (
            self.channels,
            self.height,
            self.width,
        ):
            raise ValueError(
                f"update_frame shape mismatch: expected {(self.channels, self.height, self.width)}, "
                f"got {tuple(equirect_tensor_cxhxw_rgb_uint8.shape)}"
            )
        t = equirect_tensor_cxhxw_rgb_uint8.to(self.device).contiguous()
        self.equirect_tensor_cxhxw_rgb_uint8 = t
        self.e2p_instance._img_tensor_cxhxw_rgb_uint8 = t
        self.e2p_instance._img_float = None

    def calculate_theta_phi_from_bbox(self, bbox_np: np.ndarray):
        # Truncating to int matches the detector's pixel-grid resolution and keeps
        # the angles stable frame to frame for a stationary face.
        x1, y1, x2, y2 = map(int, bbox_np[:4])
        return self.geometry.bbox_to_theta_phi((x1, y1, x2, y2))

    def get_perspective_crop(
        self,
        FOV: float,
        THETA: float,
        PHI: float,
        height: int,
        width: int,
        is_left_eye: bool | None = None,
    ) -> torch.Tensor:
        """
        Returns a perspective crop as a Torch tensor (C, H, W) in RGB, uint8 format, on GPU.

        :param is_left_eye: which eye THETA falls in, or None to derive it from THETA.
            Only consulted for projections that are defined per-eye (fisheye) or when
            coverage is partial, where the crop must not sample the neighbouring eye.
        """
        if is_left_eye is None:
            is_left_eye = self.geometry.eye_of_theta(THETA)
        # E2P_Equirectangular.GetPerspective now returns a Torch tensor (CHW, RGB, uint8)
        persp_torch_cxhxw_rgb_uint8 = self.e2p_instance.GetPerspective(
            FOV,
            THETA,
            PHI,
            height,
            width,
            geometry=self.geometry,
            is_left_eye=is_left_eye,
        )
        return persp_torch_cxhxw_rgb_uint8


class PerspectiveConverter:
    def __init__(
        self,
        base_equirect_image_data_rgb_uint8: np.ndarray | torch.Tensor,
        device: torch.device,
        geometry: VRGeometry | None = None,
    ):
        """
        Initializes with the base equirectangular image data (used for dimensions and as background).
        :param base_equirect_image_data_rgb_uint8: NumPy array (H, W, C) or Torch tensor (C, H, W) in RGB, uint8 format.
        :param device: PyTorch device to use.
        :param geometry: how the frame's pixels map to directions.  Defaults to the
            historical VR180 side-by-side assumption.
        """

        self.device = device
        # Only store dimensions — the full pixel data is never used after __init__.
        # Previously a full GPU uint8 tensor was kept alive permanently, wasting
        # ~5–25 MB of VRAM per cached PerspectiveConverter instance.
        if isinstance(base_equirect_image_data_rgb_uint8, torch.Tensor):
            c, h, w = base_equirect_image_data_rgb_uint8.shape
        else:
            h, w, c = base_equirect_image_data_rgb_uint8.shape
        self.orig_height: int = h
        self.orig_width: int = w
        self.orig_channels: int = c
        self.geometry = geometry or VRGeometry(frame_height=h, frame_width=w)
        # Bounded LRU cache for GaussianBlur instances (keyed by kernel_size, sigma).
        # A plain dict would grow unbounded across frames with varying face sizes.
        self._blur_cache: OrderedDict[tuple, torch.nn.Module] = OrderedDict()
        self._blur_cache_max = 32

    def _apply_feathering(
        self,
        mask_torch: torch.Tensor,
        feather_radius: int = 15,
        blur_sigma_factor: float = 0.5,
        erosion_kernel_size: int = 5,
    ) -> torch.Tensor:
        """Applies feathering to a Torch mask using a memory-efficient erosion followed by Gaussian blur.
        :param mask_torch: Torch tensor (1, H, W) or (H, W), boolean or float, on GPU.
        :param feather_radius: The approximate radius of the feathering effect (in pixels).
        :param blur_sigma_factor: Factor to determine sigma from feather_radius.
        :param erosion_kernel_size: Size of the kernel for the erosion step. Must be an odd integer.
        :return: Feathered mask as Torch tensor (1, H, W), float, on GPU.
        """
        mask_float_torch = mask_torch.float()
        if mask_float_torch.ndim == 2:  # HW
            mask_float_torch = mask_float_torch.unsqueeze(0)  # 1HW
        if mask_float_torch.ndim == 3 and mask_float_torch.shape[0] != 1:
            mask_float_torch = mask_float_torch[0:1, :, :]

        # --- EROSION STEP (Memory-Efficient using max_pool2d) ---
        eroded_mask = mask_float_torch
        if erosion_kernel_size > 1:
            kernel_size_er = (
                erosion_kernel_size
                if erosion_kernel_size % 2 != 0
                else erosion_kernel_size + 1
            )
            padding = kernel_size_er // 2

            # Erosion = 1 - Dilation(1 - mask). Dilation of a binary mask is equivalent to max_pool2d.
            inverted_mask = 1.0 - mask_float_torch
            # Add batch dimension for max_pool2d, which expects (N, C, H, W)
            dilated_inverted = F.max_pool2d(
                inverted_mask.unsqueeze(0),
                kernel_size=kernel_size_er,
                stride=1,
                padding=padding,
            )
            eroded_mask = 1.0 - dilated_inverted.squeeze(0)

        # --- BLUR STEP for feathering (separable 1D GPU-cached Gaussian blur) ---
        kernel_size_blur = max(3, 2 * feather_radius + 1)
        sigma = max(1.0, float(feather_radius) * blur_sigma_factor)

        blur_key = (kernel_size_blur, sigma)
        if blur_key not in self._blur_cache:
            if len(self._blur_cache) >= self._blur_cache_max:
                self._blur_cache.popitem(last=False)  # evict oldest
            self._blur_cache[blur_key] = (kernel_size_blur, sigma)
        else:
            # Move to end (most-recently-used) for LRU eviction ordering
            self._blur_cache.move_to_end(blur_key)

        feathered_mask = faceutil.gaussian_blur_fast(
            eroded_mask, kernel_size_blur, sigma
        )

        feathered_mask = torch.clamp(feathered_mask, 0.0, 1.0)

        return feathered_mask  # Returns 1HW float mask

    def stitch_single_perspective(
        self,
        target_equirect_torch_cxhxw_rgb_uint8: torch.Tensor,
        processed_crop_torch_cxhxw_rgb_uint8: torch.Tensor,
        theta: float,
        phi: float,
        fov: float,
        is_left_eye: bool | None = None,  # None = single-eye (full-frame) mode
        persp_alpha_mask: torch.Tensor | None = None,
    ):
        """
        Stitches a single processed perspective crop back into the target equirectangular image.
        Modifies target_equirect_torch_cxhxw_rgb_uint8 in place.

        When ``persp_alpha_mask`` is supplied (VR-Q1/VR-Q2), projects RGB+alpha
        strictly over the tight equirectangular ROI slice(s) via ``GetEquirecROI``
        and alpha-blends in-place on the ROI with zero full-frame allocation and
        zero feathering halo.
        """
        if (
            processed_crop_torch_cxhxw_rgb_uint8 is None
            or processed_crop_torch_cxhxw_rgb_uint8.numel() == 0
        ):
            print(
                f"[WARN] stitch_single_perspective: processed_crop is None or empty. Skipping stitch for theta={theta}, phi={phi}."
            )
            return

        p2e_instance = P2E_Perspective(
            processed_crop_torch_cxhxw_rgb_uint8,
            FOV=fov,
            THETA=theta,
            PHI=phi,
            geometry=self.geometry,
            is_left_eye=is_left_eye,
        )

        # VR-Q1 + VR-Q2 fast path: ROI-only 4-channel RGBA bicubic P2E blending.
        if persp_alpha_mask is not None:
            roi_results = p2e_instance.GetEquirecROI(
                self.orig_height,
                self.orig_width,
                geometry=self.geometry,
                persp_alpha_mask=persp_alpha_mask,
            )
            for y0, y1, x0, x1, rgb_float_roi, alpha_float_roi in roi_results:
                target_roi = target_equirect_torch_cxhxw_rgb_uint8[:, y0:y1, x0:x1]
                target_roi_float = target_roi.float()
                # target = target + (component - target) * alpha  (in-place)
                rgb_float_roi.sub_(target_roi_float).mul_(alpha_float_roi)
                target_roi_float.add_(rgb_float_roi)
                target_roi.copy_(target_roi_float.clamp_(0.0, 255.0).round_().byte())
            del p2e_instance, roi_results
            return

        # Phase 5: ROI-only fallback when persp_alpha_mask is None (e.g., VR Face Detailer,
        # Makeup, overlays, or direct callers). Avoids allocating full-frame 8K float grids
        # and full-frame feathering (~1.5 GB -> ~25 MB VRAM) while preserving exact erosion
        # and blur behavior across both frame borders and interior eye seams.
        feather_radius_val = 12
        erosion_k = 2 * feather_radius_val + 1  # = 25
        roi_results = p2e_instance.GetEquirecROI(
            self.orig_height,
            self.orig_width,
            geometry=self.geometry,
            persp_alpha_mask=None,
            margin_px=2 * feather_radius_val + 4,
        )
        pad_guard = 2 * feather_radius_val  # exact erosion radius + blur radius margin
        for y0, y1, x0, x1, rgb_float_roi, mask_float_roi in roi_results:
            roi_h = y1 - y0
            roi_w = x1 - x0
            # Pad interior-clipped edges with 0.0 so erosion (max_pool2d on 1-mask)
            # treats pixels outside the ROI / across an eye seam identically to full-frame zeros.
            pad_l = pad_guard if x0 > 0 else 0
            pad_r = pad_guard if x1 < self.orig_width else 0
            pad_t = pad_guard if y0 > 0 else 0
            pad_b = pad_guard if y1 < self.orig_height else 0
            if pad_l or pad_r or pad_t or pad_b:
                mask_work = F.pad(
                    mask_float_roi,
                    (pad_l, pad_r, pad_t, pad_b),
                    mode="constant",
                    value=0.0,
                )
            else:
                mask_work = mask_float_roi

            feathered_work = self._apply_feathering(
                mask_work,
                feather_radius=feather_radius_val,
                blur_sigma_factor=0.5,
                erosion_kernel_size=erosion_k,
            )
            feathered_roi = feathered_work[
                :, pad_t : pad_t + roi_h, pad_l : pad_l + roi_w
            ]

            target_roi = target_equirect_torch_cxhxw_rgb_uint8[:, y0:y1, x0:x1]
            target_roi_float = target_roi.float()
            rgb_float_roi.sub_(target_roi_float).mul_(feathered_roi)
            target_roi_float.add_(rgb_float_roi)
            target_roi.copy_(target_roi_float.clamp_(0.0, 255.0).round_().byte())
            del mask_work, feathered_work, feathered_roi, target_roi_float

        del p2e_instance, roi_results
