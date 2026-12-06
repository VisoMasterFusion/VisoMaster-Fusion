import math
import threading
from collections import OrderedDict
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.helpers.vr_geometry import VRGeometry, frame_pixel_rays

# P2E-CACHE-01: module-level (grid, mask_out) cache — purely geometric, so the same
# (theta, phi, fov, crop_h, crop_w, eq_h, eq_w) always produces the same tensors.
# Cache hit skips the expensive H×W matrix-multiply, projection, and mask creation,
# leaving only the image-dependent F.grid_sample call (unavoidable per frame).
# CPU RAM cost: grid=(1,H,W,2) float32 + mask=(1,H,W) bool ≈ 17 MB at 1080p, 64 MB at 4K.
# 4 entries covers 2 faces × 2 eyes in a typical VR recording session with stable positions.
# Kept at 4 (not 8) to limit CPU RAM pressure: 4×64 MB = 256 MB vs 8×64 MB = 512 MB at 4K.
# Thread-safe: _P2E_GRID_MASK_CACHE_LOCK guards all read-modify-write sequences so
# concurrent pool workers cannot race on eviction (KeyError on dict access).
# NOTE: .cpu() transfers happen OUTSIDE the lock to avoid holding the lock during slow
# GPU→CPU copies (64 MB per entry) which would block all 8 pool workers sequentially.
_P2E_GRID_MASK_CACHE: OrderedDict = OrderedDict()
_P2E_GRID_MASK_CACHE_MAX = 4
_P2E_GRID_MASK_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB soft VRAM budget (MEM-03)
_P2E_GRID_MASK_CACHE_LOCK = threading.Lock()

_FRAME_XYZ_GRID_CACHE: OrderedDict = OrderedDict()
_FRAME_XYZ_GRID_CACHE_MAX = 8
_FRAME_XYZ_GRID_CACHE_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB soft CPU RAM budget (MEM-03)
_FRAME_XYZ_GRID_CACHE_LOCK = threading.Lock()


def _tensor_tuple_nbytes(items) -> int:
    total = 0
    for item in items:
        if isinstance(item, torch.Tensor):
            total += item.element_size() * item.nelement()
    return total


# calculates the 3D coordinate grid for the output frame.
# Always stored on CPU — callers move to device as needed, keeping GPU memory free.
# Bounded by both entry count (8) and soft byte budget (1 GiB, always keeping >= 1
# entry) so 8K/multi-resolution sessions cannot bloat CPU RAM (MEM-03).
def _get_frame_xyz_grid_cached(
    geometry: VRGeometry, is_left_eye: "bool | None"
) -> tuple[torch.Tensor, "torch.Tensor | None"]:
    """
    Generates and caches a grid of 3D Cartesian unit vectors corresponding to
    pixels in the source frame, plus a validity mask (None when every pixel
    carries a usable direction). Cached on CPU to avoid GPU fragmentation.
    """
    cache_key = (geometry, is_left_eye)
    with _FRAME_XYZ_GRID_CACHE_LOCK:
        cached = _FRAME_XYZ_GRID_CACHE.get(cache_key)
        if cached is not None:
            _FRAME_XYZ_GRID_CACHE.move_to_end(cache_key)
            return cached

    print(
        f"[VR Grid Cache] Generating new {geometry.projection} XYZ grid for "
        f"{geometry.frame_width}x{geometry.frame_height} "
        f"at {geometry.coverage_deg:g}° coverage on cpu..."
    )
    result = frame_pixel_rays(geometry, is_left_eye, torch.device("cpu"))
    new_bytes = _tensor_tuple_nbytes(result)
    with _FRAME_XYZ_GRID_CACHE_LOCK:
        existing = _FRAME_XYZ_GRID_CACHE.get(cache_key)
        if existing is not None:
            _FRAME_XYZ_GRID_CACHE.move_to_end(cache_key)
            return existing
        total_bytes = sum(
            _tensor_tuple_nbytes(v) for v in _FRAME_XYZ_GRID_CACHE.values()
        )
        while len(_FRAME_XYZ_GRID_CACHE) >= _FRAME_XYZ_GRID_CACHE_MAX or (
            len(_FRAME_XYZ_GRID_CACHE) > 0
            and total_bytes + new_bytes > _FRAME_XYZ_GRID_CACHE_MAX_BYTES
        ):
            _, evicted = _FRAME_XYZ_GRID_CACHE.popitem(last=False)
            total_bytes -= _tensor_tuple_nbytes(evicted)
        _FRAME_XYZ_GRID_CACHE[cache_key] = result
    return result


def _clear_frame_xyz_grid_cache() -> None:
    with _FRAME_XYZ_GRID_CACHE_LOCK:
        _FRAME_XYZ_GRID_CACHE.clear()


_get_frame_xyz_grid_cached.cache_clear = _clear_frame_xyz_grid_cache  # type: ignore[attr-defined]


def clear_p2e_caches() -> None:
    """Release the cached pixel→ray grids, rotation matrices, and (grid, mask) pairs.

    Called between jobs so entries built for one video's resolution and VR
    geometry do not sit on CPU and GPU memory while the next one runs.
    """
    _get_frame_xyz_grid_cached.cache_clear()
    _get_rotation_matrices_cached.cache_clear()
    with _P2E_GRID_MASK_CACHE_LOCK:
        _P2E_GRID_MASK_CACHE.clear()


# This function should be at the module level
@lru_cache(
    maxsize=1024
)  # Bounded: prevents unbounded GPU tensor accumulation for long videos
def _get_rotation_matrices_raw(THETA_deg: float, PHI_deg: float, device_str: str):
    """
    Calculates and caches rotation matrices.
    THETA_deg, PHI_deg are in degrees.
    device_str is the string representation of the torch device.
    """
    device = torch.device(device_str)
    y_axis_np = np.array([0.0, 1.0, 0.0], np.float32)
    z_axis_np = np.array([0.0, 0.0, 1.0], np.float32)

    # Convert degrees to radians for Rodrigues
    theta_rad_val = np.radians(THETA_deg)
    phi_rad_val = np.radians(PHI_deg)

    # 1. Yaw rotation
    R1_np, _ = cv2.Rodrigues(z_axis_np * theta_rad_val)

    # 2. Pitch rotation axis and matrix
    rotated_y_axis_np = np.dot(R1_np, y_axis_np)
    # PHI is up/down angle. Negative PHI in Rodrigues often means rotating "upwards" from XY plane around the new Y.
    R2_np, _ = cv2.Rodrigues(rotated_y_axis_np * -phi_rad_val)

    # Orthogonal rotation matrices satisfy R^-1 == R^T (avoids np.linalg.inv).
    R1_inv_torch = torch.from_numpy(np.ascontiguousarray(R1_np.T)).float().to(device)
    R2_inv_torch = torch.from_numpy(np.ascontiguousarray(R2_np.T)).float().to(device)
    ready_event = None
    if R1_inv_torch.is_cuda:
        ready_event = torch.cuda.Event()
        ready_event.record(torch.cuda.current_stream(R1_inv_torch.device))

    return R1_inv_torch, R2_inv_torch, ready_event


def _get_rotation_matrices_cached(THETA_deg: float, PHI_deg: float, device_str: str):
    R1_inv_torch, R2_inv_torch, ready_event = _get_rotation_matrices_raw(
        THETA_deg, PHI_deg, device_str
    )
    if R1_inv_torch.is_cuda:
        cur_stream = torch.cuda.current_stream(R1_inv_torch.device)
        if ready_event is not None:
            cur_stream.wait_event(ready_event)
        R1_inv_torch.record_stream(cur_stream)
        R2_inv_torch.record_stream(cur_stream)
    return R1_inv_torch, R2_inv_torch


_get_rotation_matrices_cached.cache_clear = _get_rotation_matrices_raw.cache_clear  # type: ignore[attr-defined]
_get_rotation_matrices_cached.cache_info = _get_rotation_matrices_raw.cache_info  # type: ignore[attr-defined]


class Perspective:
    def __init__(
        self,
        img_tensor_cxhxw_rgb_uint8: torch.Tensor,
        FOV: float,
        THETA: float,
        PHI: float,
        geometry: "VRGeometry | None" = None,
        is_left_eye: "bool | None" = None,
    ):
        """
        Initializes with a perspective image tensor.
        :param img_tensor_cxhxw_rgb_uint8: Torch tensor (C, H, W) in RGB, uint8 format, on GPU.
        :param geometry: how the target frame's pixels map to directions.  None keeps
            the historical assumption of a 360°x180° equirect frame (VR180 SBS); the
            frame size is then filled in by GetEquirec, which is where it is known.
        :param is_left_eye: which eye this crop belongs to, or None for a single-view frame.
        """
        if not isinstance(img_tensor_cxhxw_rgb_uint8, torch.Tensor):
            raise ValueError("Input must be a PyTorch tensor.")
        if img_tensor_cxhxw_rgb_uint8.ndim != 3:
            raise ValueError("Input tensor must be 3-dimensional (C, H, W).")

        self._img_tensor_cxhxw_rgb_float = (
            img_tensor_cxhxw_rgb_uint8.float() / 255.0
        )  # Normalize to [0,1]
        self.device = img_tensor_cxhxw_rgb_uint8.device
        self._channels, self._height, self._width = (
            self._img_tensor_cxhxw_rgb_float.shape
        )

        self.geometry = geometry
        self.is_left_eye = is_left_eye

        # Store original THETA, PHI degrees and device string for caching rotation matrices
        self.THETA_deg_for_cache = THETA
        self.PHI_deg_for_cache = PHI
        self.device_str_for_cache = str(self.device)

        self._init_params(FOV, THETA, PHI)

    def _init_params(self, FOV, THETA, PHI):
        self.wFOV = float(FOV)
        self.THETA_deg_for_cache = float(THETA)
        self.PHI_deg_for_cache = float(PHI)
        self.THETA_rad = math.radians(self.THETA_deg_for_cache)
        self.PHI_rad = math.radians(self.PHI_deg_for_cache)
        self.hFOV = float(self._height) / float(self._width) * self.wFOV
        self.w_len = math.tan(math.radians(self.wFOV / 2.0))
        self.h_len = math.tan(math.radians(self.hFOV / 2.0))

        # Populate rotation matrices eagerly when geometry is already known;
        # when geometry is None, _resolve_geometry_and_rotations() computes the
        # exact eye-relative rotation after constructing the default VRGeometry.
        self.rotation_theta_deg = (
            self.THETA_deg_for_cache
            if self.geometry is None
            else float(
                self.geometry.rotation_theta(self.THETA_deg_for_cache, self.is_left_eye)
            )
        )
        self.R1, self.R2 = _get_rotation_matrices_cached(
            self.rotation_theta_deg, self.PHI_deg_for_cache, self.device_str_for_cache
        )

    def SetParameters(self, FOV, THETA, PHI):
        self._init_params(FOV, THETA, PHI)

    def _resolve_geometry_and_rotations(
        self,
        height: int,
        width: int,
        geometry: "VRGeometry | None" = None,
    ) -> tuple[VRGeometry, torch.Tensor, torch.Tensor]:
        resolved = geometry if geometry is not None else self.geometry
        if resolved is None:
            resolved = VRGeometry(frame_height=height, frame_width=width)
        elif (resolved.frame_height, resolved.frame_width) != (height, width):
            raise ValueError(
                f"geometry describes a {resolved.frame_width}x{resolved.frame_height} "
                f"frame but GetEquirec was asked for {width}x{height}"
            )
        rot_theta = float(
            resolved.rotation_theta(self.THETA_deg_for_cache, self.is_left_eye)
        )
        R1, R2 = _get_rotation_matrices_cached(
            rot_theta, self.PHI_deg_for_cache, self.device_str_for_cache
        )
        self.rotation_theta_deg = rot_theta
        self.R1, self.R2 = R1, R2
        return resolved, R1, R2

    def GetEquirec(self, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        # P2E-CACHE-01: (grid, mask_out) are purely geometric — same theta/phi/fov/size
        # gives identical results every frame.  Cache to skip the expensive H×W matrix-
        # multiply, projection, and mask creation on every stitch call for stable faces.
        # Only F.grid_sample (image-dependent) is executed on every call.
        geometry, R1, R2 = self._resolve_geometry_and_rotations(height, width)

        # The grid also depends on the projection, coverage and eye, so the geometry
        # is part of the key — otherwise switching coverage mid-session would keep
        # reusing a grid built for the previous one.
        _cache_key = (
            self.THETA_deg_for_cache,
            self.PHI_deg_for_cache,
            self.wFOV,
            self._height,
            self._width,
            height,
            width,
            geometry,
            self.is_left_eye,
            str(self.device),
        )
        # Thread-safe LRU cache lookup — promote on hit (VR-Q2).
        with _P2E_GRID_MASK_CACHE_LOCK:
            _cached = _P2E_GRID_MASK_CACHE.get(_cache_key)
            if _cached is not None:
                _P2E_GRID_MASK_CACHE.move_to_end(_cache_key)

        if _cached is not None:
            grid, mask_out, _p2e_ready_event = _cached
            if grid.is_cuda:
                _cur_stream = torch.cuda.current_stream(grid.device)
                if _p2e_ready_event is not None:
                    _cur_stream.wait_event(_p2e_ready_event)
                grid.record_stream(_cur_stream)
                mask_out.record_stream(_cur_stream)
        else:
            # Call the cached function to get the 3D coordinate grid (stored on CPU).
            # Move to device for the matrix multiply and projection.
            xyz_equ_norm, pixel_valid = _get_frame_xyz_grid_cached(
                geometry, self.is_left_eye
            )
            xyz_equ_norm = xyz_equ_norm.to(self.device)
            if pixel_valid is not None:
                pixel_valid = pixel_valid.to(self.device)

            # Rotate these 3D points (from equirect space to perspective camera's view space)
            xyz_flat = xyz_equ_norm.reshape(-1, 3).T  # (3, H*W)
            # R1, R2 are inverse rotations from _get_rotation_matrices_cached
            rotated_xyz_flat = R1 @ R2 @ xyz_flat
            rotated_xyz_persp_view = rotated_xyz_flat.T.reshape(
                height, width, 3
            )  # H, W, 3

            # Perspective projection: u = x'/z', v = y'/z'
            depth_val = rotated_xyz_persp_view[..., 0]
            is_in_front = depth_val > 1e-5  # Points in front of the camera

            # Normalized screen coordinates (relative to camera's principal axis)
            u_norm = torch.full_like(depth_val, float("inf"))
            v_norm = torch.full_like(depth_val, float("inf"))

            safe_depth_divisor = torch.where(
                is_in_front, depth_val, torch.ones_like(depth_val)
            )
            u_norm = torch.where(
                is_in_front, rotated_xyz_persp_view[..., 1] / safe_depth_divisor, u_norm
            )
            v_norm = torch.where(
                is_in_front, rotated_xyz_persp_view[..., 2] / safe_depth_divisor, v_norm
            )

            # Check FOV conditions
            fov_conditions = (
                (u_norm >= -self.w_len)
                & (u_norm <= self.w_len)
                & (v_norm >= -self.h_len)
                & (v_norm <= self.h_len)
            )

            mask = is_in_front & fov_conditions  # H, W boolean tensor
            if pixel_valid is not None:
                # Fisheye / Both-Eyes: pixels outside the lens circle, or belonging
                # to the other eye, hold no direction and must never be written to.
                mask = mask & pixel_valid

            grid_x_persp = u_norm / self.w_len
            grid_y_persp = -(
                v_norm / self.h_len
            )  # Invert Y-axis for grid_sample convention

            # Clamp out-of-FOV coords to ±1.0 (boundary) and use padding_mode='border'.
            grid_x_persp = torch.where(
                mask, grid_x_persp, torch.clamp(grid_x_persp, -1.0, 1.0)
            )
            grid_y_persp = torch.where(
                mask, grid_y_persp, torch.clamp(grid_y_persp, -1.0, 1.0)
            )

            grid = torch.stack((grid_x_persp, grid_y_persp), dim=2).unsqueeze(
                0
            )  # 1, H_out, W_out, 2
            mask_out = mask.unsqueeze(0)  # 1, H, W

            _p2e_ready_event = None
            if grid.is_cuda:
                _p2e_ready_event = torch.cuda.Event()
                _p2e_ready_event.record(torch.cuda.current_stream(grid.device))

            with _P2E_GRID_MASK_CACHE_LOCK:
                if _cache_key not in _P2E_GRID_MASK_CACHE:
                    new_entry = (
                        grid,
                        mask_out,
                        _p2e_ready_event,
                    )
                    new_bytes = _tensor_tuple_nbytes(new_entry)
                    total_bytes = sum(
                        _tensor_tuple_nbytes(v) for v in _P2E_GRID_MASK_CACHE.values()
                    )
                    while len(_P2E_GRID_MASK_CACHE) >= _P2E_GRID_MASK_CACHE_MAX or (
                        len(_P2E_GRID_MASK_CACHE) > 0
                        and total_bytes + new_bytes > _P2E_GRID_MASK_CACHE_MAX_BYTES
                    ):
                        _, evicted = _P2E_GRID_MASK_CACHE.popitem(last=False)
                        total_bytes -= _tensor_tuple_nbytes(evicted)
                    _P2E_GRID_MASK_CACHE[_cache_key] = new_entry

            del xyz_equ_norm, xyz_flat, rotated_xyz_flat, rotated_xyz_persp_view
            del depth_val, is_in_front, safe_depth_divisor, u_norm, v_norm
            del fov_conditions, mask, grid_x_persp, grid_y_persp, pixel_valid

        # Image-dependent bicubic sampling (VR-Q3) — always executed (image changes every frame)
        equirect_component_float = F.grid_sample(
            self._img_tensor_cxhxw_rgb_float.unsqueeze(0),
            grid,
            mode="bicubic",
            padding_mode="border",
            align_corners=True,
        )

        # P2E-MEM-02 + VR-Q3: convert to uint8 in-place with bicubic ringing clamp & rounding.
        equirect_component_uint8 = (
            equirect_component_float.squeeze_(0)
            .mul_(255.0)
            .clamp_(0.0, 255.0)
            .round_()
            .byte()
        )
        del equirect_component_float

        return equirect_component_uint8, mask_out

    def GetEquirecROI(
        self,
        height: int,
        width: int,
        geometry: "VRGeometry | None" = None,
        persp_alpha_mask: "torch.Tensor | None" = None,
    ) -> list[tuple[int, int, int, int, torch.Tensor, torch.Tensor]]:
        """Project this perspective crop strictly onto its tight equirect ROI slice(s).

        When ``persp_alpha_mask`` is provided, packs RGB + alpha into a 4-channel
        ``(1, 4, H_crop, W_crop)`` tensor and samples both together in a single
        bicubic ``F.grid_sample`` call over each ROI slice.

        Returns a list of ``(y0, y1, x0, x1, rgb_float_roi, alpha_float_roi)`` where:
        - ``rgb_float_roi`` has shape ``(3, y1 - y0, x1 - x0)`` in ``[0.0, 255.0]``
        - ``alpha_float_roi`` has shape ``(1, y1 - y0, x1 - x0)`` in ``[0.0, 1.0]``
        """
        resolved_geom, R1, R2 = self._resolve_geometry_and_rotations(
            height, width, geometry
        )
        aspect_ratio = float(self._height) / float(self._width)
        rois = resolved_geom.compute_crop_equirect_rois(
            fov_deg=self.wFOV,
            theta_deg=self.THETA_deg_for_cache,
            phi_deg=self.PHI_deg_for_cache,
            is_left_eye=self.is_left_eye,
            margin_px=4,
            aspect_ratio=aspect_ratio,
        )
        if not rois:
            return []

        has_alpha = persp_alpha_mask is not None
        if has_alpha:
            alpha_t = persp_alpha_mask.to(device=self.device, dtype=torch.float32)
            if alpha_t.ndim == 2:
                alpha_t = alpha_t.unsqueeze(0)
            elif alpha_t.ndim == 3 and alpha_t.shape[0] != 1:
                alpha_t = alpha_t[0:1]
            if alpha_t.shape[-2:] != (self._height, self._width):
                alpha_t = F.interpolate(
                    alpha_t.unsqueeze(0),
                    size=(self._height, self._width),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            alpha_t = alpha_t.clamp(0.0, 1.0)
            src_4d = torch.cat(
                (self._img_tensor_cxhxw_rgb_float, alpha_t), dim=0
            ).unsqueeze(0)  # (1, 4, H_crop, W_crop)
        else:
            src_4d = self._img_tensor_cxhxw_rgb_float.unsqueeze(
                0
            )  # (1, 3, H_crop, W_crop)

        xyz_equ_norm_cpu, pixel_valid_cpu = _get_frame_xyz_grid_cached(
            resolved_geom, self.is_left_eye
        )
        rot_inv = R1 @ R2  # (3, 3)

        results: list[tuple[int, int, int, int, torch.Tensor, torch.Tensor]] = []
        for y0, y1, x0, x1 in rois:
            roi_h = y1 - y0
            roi_w = x1 - x0
            if roi_h <= 0 or roi_w <= 0:
                continue

            xyz_roi = xyz_equ_norm_cpu[y0:y1, x0:x1].to(self.device)
            valid_roi = (
                pixel_valid_cpu[y0:y1, x0:x1].to(self.device)
                if pixel_valid_cpu is not None
                else None
            )

            xyz_flat = xyz_roi.reshape(-1, 3).T
            rotated_xyz = (rot_inv @ xyz_flat).T.reshape(roi_h, roi_w, 3)

            depth_val = rotated_xyz[..., 0]
            is_in_front = depth_val > 1e-5
            safe_depth = torch.where(is_in_front, depth_val, torch.ones_like(depth_val))
            u_norm = torch.where(
                is_in_front,
                rotated_xyz[..., 1] / safe_depth,
                torch.full_like(depth_val, float("inf")),
            )
            v_norm = torch.where(
                is_in_front,
                rotated_xyz[..., 2] / safe_depth,
                torch.full_like(depth_val, float("inf")),
            )

            mask = (
                is_in_front
                & (u_norm >= -self.w_len)
                & (u_norm <= self.w_len)
                & (v_norm >= -self.h_len)
                & (v_norm <= self.h_len)
            )
            if valid_roi is not None:
                mask = mask & valid_roi

            grid_x = u_norm / self.w_len
            grid_y = -(v_norm / self.h_len)
            grid_x = torch.where(mask, grid_x, torch.clamp(grid_x, -1.0, 1.0))
            grid_y = torch.where(mask, grid_y, torch.clamp(grid_y, -1.0, 1.0))
            grid = torch.stack((grid_x, grid_y), dim=2).unsqueeze(0)

            sampled = F.grid_sample(
                src_4d,
                grid,
                mode="bicubic",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0)

            rgb_float_roi = sampled[:3].clamp(0.0, 1.0).mul_(255.0)
            mask_float = mask.unsqueeze(0).float()
            if has_alpha:
                # N-M18: Softly feather the outermost ~3px rim of the perspective crop
                # so capped-FOV crops never leave a hard binary border seam.
                edge_dist = torch.minimum(
                    (1.0 - grid_x.abs()).clamp(min=0.0),
                    (1.0 - grid_y.abs()).clamp(min=0.0),
                )
                feather_norm = max(
                    6.0 / float(max(int(src_4d.shape[-2]), int(src_4d.shape[-1]), 1)),
                    0.01,
                )
                border_feather = (edge_dist / feather_norm).clamp(0.0, 1.0).unsqueeze(0)
                alpha_float_roi = (
                    sampled[3:4].clamp(0.0, 1.0) * mask_float * border_feather
                )
            else:
                alpha_float_roi = mask_float

            results.append((y0, y1, x0, x1, rgb_float_roi, alpha_float_roi))

        return results
