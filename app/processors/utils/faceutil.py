import math
from math import sin, cos, acos, degrees
from typing import Any, Sequence
import threading
from collections import OrderedDict

import numpy as np
import cv2
from skimage import transform as trans
import torch
import torch.nn.functional as F

import torchvision
from torchvision.transforms import v2

import kornia.geometry.transform as kgm
import kornia.color as kc

torchvision.disable_beta_transforms_warning()

# <--left profile
src1 = np.array(
    [
        [51.642, 50.115],
        [57.617, 49.990],
        [35.740, 69.007],
        [51.157, 89.050],
        [57.025, 89.702],
    ],
    dtype=np.float32,
)

# <--left
src2 = np.array(
    [
        [45.031, 50.118],
        [65.568, 50.872],
        [39.677, 68.111],
        [45.177, 86.190],
        [64.246, 86.758],
    ],
    dtype=np.float32,
)

# ---frontal
src3 = np.array(
    [
        [39.730, 51.138],
        [72.270, 51.138],
        [56.000, 68.493],
        [42.463, 87.010],
        [69.537, 87.010],
    ],
    dtype=np.float32,
)

# -->right
src4 = np.array(
    [
        [46.845, 50.872],
        [67.382, 50.118],
        [72.737, 68.111],
        [48.167, 86.758],
        [67.236, 86.190],
    ],
    dtype=np.float32,
)

# -->right profile
src5 = np.array(
    [
        [54.796, 49.990],
        [60.771, 50.115],
        [76.673, 69.007],
        [55.388, 89.702],
        [61.257, 89.050],
    ],
    dtype=np.float32,
)

# Pitch Up
src6 = np.array(
    [
        [39.730, 55.000],  # LE (Shifted Down)
        [72.270, 55.000],  # RE (Shifted Down)
        [56.000, 64.000],  # Nose (Shifted Up/Closer to eyes)
        [42.463, 78.000],  # LM (Shifted Up)
        [69.537, 78.000],  # RM (Shifted Up)
    ],
    dtype=np.float32,
)

# Pitch Down
src7 = np.array(
    [
        [39.730, 45.000],  # LE (Shifted Up)
        [72.270, 45.000],  # RE (Shifted Up)
        [56.000, 75.000],  # Nose (Shifted Down/Further from eyes)
        [42.463, 95.000],  # LM (Shifted Down)
        [69.537, 95.000],  # RM (Shifted Down)
    ],
    dtype=np.float32,
)

# Canonical 5-template yaw set (src1..src5). Custom pitch templates src6/src7
# caused near-profile crop-scale popping across frames and are excluded.
src = np.array([src1, src2, src3, src4, src5])
src_map = {112: src, 224: src * 2}

arcface_src = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

arcface_src = np.expand_dims(arcface_src, axis=0)

# Definisci i punti di riferimento come tensore PyTorch
arcface_src_cuda = torch.tensor(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=torch.float32,
)  # Shape: (5, 2)

# F-09: module-level constant matrices for color-space conversions (avoid re-allocating per call)
_RGB_TO_YUV = torch.tensor(
    [
        [0.299, 0.587, 0.114],
        [-0.14713, -0.28886, 0.436],
        [0.615, -0.51499, -0.10001],
    ],
    dtype=torch.float32,
)

_YUV_TO_RGB = torch.tensor(
    [[1, 0, 1.13983], [1, -0.39465, -0.58060], [1, 2.03211, 0]],
    dtype=torch.float32,
)


# --- Thread-safe caches for deterministic geometric masks & kernels ---
def _cache_record_ready(tensor: torch.Tensor) -> tuple[torch.Tensor, int | None, Any]:
    """Packages a cached tensor with its creator CUDA stream ID and completion event."""
    if tensor.is_cuda:
        stream = torch.cuda.current_stream(tensor.device)
        ev = torch.cuda.Event()
        ev.record(stream)
        return (tensor, int(stream.cuda_stream), ev)
    return (tensor, None, None)


def _cache_wait_and_record(
    entry: tuple[torch.Tensor, int | None, Any] | torch.Tensor,
) -> torch.Tensor:
    """Orders cross-stream reads behind creator completion and records stream usage."""
    if not isinstance(entry, tuple):
        return entry
    tensor, creator_stream_id, ready_event = entry
    if tensor.is_cuda:
        cur_stream = torch.cuda.current_stream(tensor.device)
        if (
            ready_event is not None
            and creator_stream_id is not None
            and int(cur_stream.cuda_stream) != creator_stream_id
        ):
            try:
                if not ready_event.query():
                    cur_stream.wait_event(ready_event)
            except Exception:
                cur_stream.wait_event(ready_event)
        try:
            tensor.record_stream(cur_stream)
        except Exception:
            pass
    return tensor


_FADED_MASK_CACHE_MAX = 32
_faded_mask_cache: OrderedDict[tuple, Any] = OrderedDict()
_faded_mask_lock = threading.Lock()


def clear_faded_mask_cache() -> None:
    """Explicitly releases all cached faded inner mask tensors from GPU VRAM."""
    with _faded_mask_lock:
        _faded_mask_cache.clear()


_GAUSSIAN_KERNEL_CACHE_MAX = 64
_gaussian_kernel_cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()
_gaussian_kernel_lock = threading.Lock()

_laplace_kernel_cache: dict[str, Any] = {}
_laplace_kernel_lock = threading.Lock()

_arcface_src_cache: dict[str, Any] = {}
_arcface_src_lock = threading.Lock()

_SEP_GAUSSIAN_1D_CACHE_MAX = 128
_sep_gaussian_1d_cache: OrderedDict[tuple, Any] = OrderedDict()
_sep_gaussian_1d_lock = threading.Lock()


def clear_faceutil_caches() -> None:
    """Explicitly releases all cached geometric masks, kernels, and templates from VRAM."""
    with _faded_mask_lock:
        _faded_mask_cache.clear()
    with _gaussian_kernel_lock:
        _gaussian_kernel_cache.clear()
    with _laplace_kernel_lock:
        _laplace_kernel_cache.clear()
    with _arcface_src_lock:
        _arcface_src_cache.clear()
    with _sep_gaussian_1d_lock:
        _sep_gaussian_1d_cache.clear()


def _affine_grid(
    theta: np.ndarray, height: int, width: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """``F.affine_grid(theta, ..., align_corners=True)`` for one matrix, without the matrix
    product over every pixel: each coordinate is a value of its column plus one of its row.
    """
    (a, b, tx), (c, d, ty) = theta.tolist()
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype).unsqueeze(1)
    return torch.stack((x * a + (y * b + tx), x * c + (y * d + ty)), dim=-1)[None]


@torch.no_grad()
def warp_affine_fast(
    src: torch.Tensor,
    M: np.ndarray | torch.Tensor,
    dsize: tuple[int, int],
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """Fast GPU affine warp via closed-form CPU float64 theta + F.grid_sample.

    Mathematically matches ``kornia.geometry.transform.warp_affine(..., align_corners=True)``
    while avoiding Kornia's ~12 GPU micro-kernels and GPU ``torch.inverse`` per call.
    """
    dst_h, dst_w = int(dsize[0]), int(dsize[1])
    squeezed = False
    if src.ndim == 3:
        src = src.unsqueeze(0)
        squeezed = True
    B, C, src_h, src_w = src.shape

    if isinstance(M, torch.Tensor):
        if M.ndim == 3 and M.shape[0] > 1:
            # Distinct per-batch transforms: delegate to Kornia's batched warp_affine
            out = kgm.warp_affine(
                src,
                M.to(device=src.device, dtype=src.dtype),
                dsize=(dst_h, dst_w),
                mode=mode,
                padding_mode=padding_mode,
                align_corners=align_corners,
            )
            return out.squeeze(0) if squeezed else out
        if M.device.type == "cuda":
            from app.processors.utils import platform_support

            M_np = platform_support.copy_to_cpu(M).numpy()
        else:
            M_np = M.detach().cpu().numpy()
    else:
        M_np = np.asarray(M)
        if M_np.ndim == 3 and M_np.shape[0] > 1:
            # Distinct per-batch transforms: delegate to Kornia's batched warp_affine
            out = kgm.warp_affine(
                src,
                torch.from_numpy(M_np).to(device=src.device, dtype=src.dtype),
                dsize=(dst_h, dst_w),
                mode=mode,
                padding_mode=padding_mode,
                align_corners=align_corners,
            )
            return out.squeeze(0) if squeezed else out
    if M_np.ndim == 3:
        M_np = M_np[0]

    M_64 = np.asarray(M_np[:2, :3], dtype=np.float64)
    a, b, tx = M_64[0, 0], M_64[0, 1], M_64[0, 2]
    c, d, ty = M_64[1, 0], M_64[1, 1], M_64[1, 2]
    det = a * d - b * c

    if (
        align_corners
        and src_w > 1
        and src_h > 1
        and dst_w > 1
        and dst_h > 1
        and np.all(np.isfinite(M_64))
        and abs(det) > 1e-12
        and np.isfinite(det)
    ):
        inv_det = 1.0 / det
        M_inv_3x3 = np.array(
            [
                [d * inv_det, -b * inv_det, (b * ty - d * tx) * inv_det],
                [-c * inv_det, a * inv_det, (c * tx - a * ty) * inv_det],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        N_src = np.array(
            [
                [2.0 / (src_w - 1), 0.0, -1.0],
                [0.0, 2.0 / (src_h - 1), -1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        N_dst_inv = np.array(
            [
                [(dst_w - 1) * 0.5, 0.0, (dst_w - 1) * 0.5],
                [0.0, (dst_h - 1) * 0.5, (dst_h - 1) * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        theta = (N_src @ M_inv_3x3 @ N_dst_inv)[:2, :]
        grid = _affine_grid(theta, dst_h, dst_w, src.device, src.dtype)
        if B > 1:
            grid = grid.expand(B, -1, -1, -1)
        out = F.grid_sample(
            src, grid, mode=mode, padding_mode=padding_mode, align_corners=True
        )
        return out.squeeze(0) if squeezed else out

    # Fallback for 1px degenerate dimensions, singular matrix, or align_corners=False
    M_t = (
        torch.from_numpy(M_64.astype(np.float32))
        .unsqueeze(0)
        .to(device=src.device, dtype=src.dtype)
    )
    if B > 1:
        M_t = M_t.expand(B, -1, -1)
    out = kgm.warp_affine(
        src,
        M_t,
        dsize=(dst_h, dst_w),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    return out.squeeze(0) if squeezed else out


def _get_sep_gaussian_1d(
    k: int, sigma: float, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    key = (int(k), round(float(sigma), 6), str(device), dtype)
    with _sep_gaussian_1d_lock:
        entry = _sep_gaussian_1d_cache.get(key)
        if entry is not None:
            _sep_gaussian_1d_cache.move_to_end(key)
    if entry is not None:
        return _cache_wait_and_record(entry)

    half = k // 2
    x = torch.arange(-half, half + 1, dtype=torch.float32, device=device)
    s = max(float(sigma), 1e-6)
    g = torch.exp(-0.5 * (x / s).pow(2))
    g = (g / g.sum()).to(dtype=dtype)

    rec = _cache_record_ready(g)
    with _sep_gaussian_1d_lock:
        if key not in _sep_gaussian_1d_cache:
            if len(_sep_gaussian_1d_cache) >= _SEP_GAUSSIAN_1D_CACHE_MAX:
                _sep_gaussian_1d_cache.popitem(last=False)
            _sep_gaussian_1d_cache[key] = rec
        else:
            _sep_gaussian_1d_cache.move_to_end(key)
    return g


@torch.no_grad()
def gaussian_blur_fast(
    tensor: torch.Tensor,
    kernel_size: int | tuple[int, int] | list[int],
    sigma: float | tuple[float, float] | list[float] | None = None,
) -> torch.Tensor:
    """Cached separable 1D Gaussian blur matching ``v2.functional.gaussian_blur``.

    Eliminates per-call kernel allocation overhead and skips identity ``k <= 1`` blurs.
    """
    if isinstance(kernel_size, (tuple, list)):
        kx, ky = int(kernel_size[0]), int(kernel_size[-1])
    else:
        kx = ky = int(kernel_size)
    if kx <= 1 and ky <= 1:
        return tensor.clone()
    if (kx > 1 and kx % 2 == 0) or (ky > 1 and ky % 2 == 0):
        return v2.functional.gaussian_blur(
            tensor,
            [kx, ky],
            None
            if sigma is None
            else [float(sigma[0]), float(sigma[-1])]
            if isinstance(sigma, (tuple, list))
            else [float(sigma), float(sigma)],
        )

    if sigma is None:
        sx = 0.3 * ((kx - 1) * 0.5 - 1) + 0.8
        sy = 0.3 * ((ky - 1) * 0.5 - 1) + 0.8
    elif isinstance(sigma, (tuple, list)):
        sx, sy = float(sigma[0]), float(sigma[-1])
    else:
        sx = sy = float(sigma)

    orig_ndim = tensor.ndim
    orig_dtype = tensor.dtype
    if orig_ndim == 2:
        work = tensor.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 3:
        work = tensor.unsqueeze(0)
    elif orig_ndim == 4:
        work = tensor
    else:
        return v2.functional.gaussian_blur(tensor, [kx, ky], [sx, sy])

    _, C, H, W = work.shape
    pad_x = kx // 2
    pad_y = ky // 2
    # Reflect padding requires pad < dim; fall back to torchvision if kernel exceeds image
    if (pad_x >= W and kx > 1) or (pad_y >= H and ky > 1):
        return v2.functional.gaussian_blur(tensor, [kx, ky], [sx, sy])

    cast_back = not work.is_floating_point()
    if cast_back:
        work = work.float()

    # Torchvision convention: kernel_size=[kx, ky] -> horizontal (width) uses kx, vertical uses ky
    work = F.pad(work, (pad_x, pad_x, pad_y, pad_y), mode="reflect")
    if kx > 1:
        gx = _get_sep_gaussian_1d(kx, sx, work.device, work.dtype).view(1, 1, 1, kx)
        if C > 1:
            gx = gx.expand(C, 1, 1, kx)
        work = F.conv2d(work, gx, groups=C)
    if ky > 1:
        gy = _get_sep_gaussian_1d(ky, sy, work.device, work.dtype).view(1, 1, ky, 1)
        if C > 1:
            gy = gy.expand(C, 1, ky, 1)
        work = F.conv2d(work, gy, groups=C)

    if cast_back:
        work = work.round()
        if orig_dtype == torch.uint8:
            work = work.clamp_(0, 255)
        work = work.to(dtype=orig_dtype)
    if orig_ndim == 2:
        return work.squeeze(0).squeeze(0)
    if orig_ndim == 3:
        return work.squeeze(0)
    return work


def gamma_decode_srgb_to_linear_rgb(srgb: torch.Tensor) -> torch.Tensor:
    """
    Converts sRGB [0, 1] to Linear RGB [0, 1].
    Uses Kornia's optimized CUDA kernels for exact piecewise sRGB decoding.
    Note: Kornia refers to non-linear sRGB simply as 'rgb'.
    """
    return kc.rgb_to_linear_rgb(srgb.clamp(0.0, 1.0))


def gamma_encode_linear_rgb_to_srgb(linear_rgb: torch.Tensor) -> torch.Tensor:
    """
    Converts Linear RGB [0, 1] to sRGB [0, 1].
    Uses Kornia's optimized CUDA kernels for exact piecewise sRGB encoding.
    Note: Kornia refers to non-linear sRGB simply as 'rgb'.
    """
    return kc.linear_rgb_to_rgb(linear_rgb.clamp(0.0, 1.0))


def pad_image_by_size(img, image_size):
    # Se image_size non è una tupla, crea una tupla con altezza e larghezza uguali
    if not isinstance(image_size, tuple):
        image_size = (image_size, image_size)

    # Larghezza e altezza dell'immagine
    w, h = img.size(dim=2), img.size(dim=1)

    # Dimensioni target
    target_h, target_w = image_size

    # Verifica se la larghezza o l'altezza è inferiore alle dimensioni target
    if w < target_w or h < target_h:
        # Calcolo del padding necessario a destra e in basso
        pad_right = max(target_w - w, 0)  # Assicura che il padding sia non negativo
        pad_bottom = max(target_h - h, 0)  # Assicura che il padding sia non negativo

        # Aggiungi padding all'immagine (pad_left, pad_right, pad_top, pad_bottom)
        img = torch.nn.functional.pad(
            img, (0, pad_right, 0, pad_bottom), mode="constant", value=0
        )

    return img


def _cast_warped_to_dtype(
    tensor: torch.Tensor, target_dtype: torch.dtype
) -> torch.Tensor:
    """Rounds and clamps float warp results before uint8 casts to avoid -0.5 LSB bias."""
    if target_dtype == torch.uint8:
        return tensor.round_().clamp_(0.0, 255.0).to(torch.uint8)
    return tensor.to(target_dtype)


def transform(img, center, output_size, scale, rotation):
    """
    OPTIMIZED: ROI-sliced GPU Warping via warp_affine_fast (avoids full-frame float32 cast/pad).
    """
    scale_ratio = scale
    rot = float(rotation) * np.pi / 180.0
    t1 = trans.SimilarityTransform(scale=scale_ratio)
    cx = center[0] * scale_ratio
    cy = center[1] * scale_ratio
    t2 = trans.SimilarityTransform(translation=(-1 * cx, -1 * cy))
    t3 = trans.SimilarityTransform(rotation=rot)
    t4 = trans.SimilarityTransform(translation=(output_size / 2, output_size / 2))
    t = t1 + t2 + t3 + t4
    M = t.params[0:2]

    src_h, src_w = int(img.shape[-2]), int(img.shape[-1])
    roi_info = compute_forward_warp_roi(
        M, src_h, src_w, output_size, output_size, pad=4
    )
    if roi_info is not None:
        rx1, ry1, rx2, ry2, M_roi = roi_info
        img_roi = img[..., ry1:ry2, rx1:rx2]
        img_b = img_roi.unsqueeze(0) if img_roi.dim() == 3 else img_roi
        cropped = warp_affine_fast(
            img_b.float(),
            M_roi,
            dsize=(output_size, output_size),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)
    else:
        img_p = pad_image_by_size(img, output_size)
        img_b = img_p.unsqueeze(0) if img_p.dim() == 3 else img_p
        cropped = warp_affine_fast(
            img_b.float(),
            M,
            dsize=(output_size, output_size),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)

    return _cast_warped_to_dtype(cropped, img.dtype), M


def trans_points2d(pts, M):
    # Add a column of ones to the pts array to create homogeneous coordinates
    ones_column = np.ones((pts.shape[0], 1), dtype=np.float32)
    homogeneous_pts = np.hstack([pts, ones_column])

    # Perform the matrix multiplication for all points at once
    transformed_pts = np.dot(homogeneous_pts, M.T)

    # Return only the first two columns (x and y coordinates)
    return transformed_pts[:, :2]


def trans_points3d(pts, M):
    scale = np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2)

    # Add a column of ones to the pts array to create homogeneous coordinates for 2D transformation
    ones_column = np.ones((pts.shape[0], 1), dtype=np.float32)
    homogeneous_pts = np.hstack([pts[:, :2], ones_column])

    # Perform the matrix multiplication for all points at once
    transformed_2d = np.dot(homogeneous_pts, M.T)

    # Scale the z-coordinate
    scaled_z = pts[:, 2] * scale

    # Combine the transformed 2D points with the scaled z-coordinate
    transformed_pts = np.hstack([transformed_2d[:, :2], scaled_z.reshape(-1, 1)])

    return transformed_pts


def trans_points(pts, M):
    if pts.shape[1] == 2:
        return trans_points2d(pts, M)
    else:
        return trans_points3d(pts, M)


def estimate_affine_matrix_3d23d(X, Y):
    """Using least-squares solution
    Args:
        X: [n, 3]. 3d points(fixed)
        Y: [n, 3]. corresponding 3d points(moving). Y = PX
    Returns:
        P_Affine: (3, 4). Affine camera matrix (the third row is [0, 0, 0, 1]).
    """
    X_homo = np.hstack((X, np.ones([X.shape[0], 1])))  # n x 4
    P = np.linalg.lstsq(X_homo, Y, rcond=None)[0].T  # Affine matrix. 3 x 4
    return P


def P2sRt(P):
    """decompositing camera matrix P
    Args:
        P: (3, 4). Affine Camera Matrix.
    Returns:
        s: scale factor.
        R: (3, 3). rotation matrix.
        t: (3,). translation.
    """
    t = P[:, 3]
    R1 = P[0:1, :3]
    R2 = P[1:2, :3]
    # F-13: guard against zero-norm division on both R1 and R2
    norm_r1 = np.linalg.norm(R1)
    norm_r2 = np.linalg.norm(R2)
    if (
        norm_r1 < 1e-9
        or norm_r2 < 1e-9
        or not np.isfinite(norm_r1)
        or not np.isfinite(norm_r2)
    ):
        return 1.0, np.eye(3), np.zeros(3)
    s = (norm_r1 + norm_r2) / 2.0
    r1 = R1 / norm_r1
    r2 = R2 / norm_r2
    r3 = np.cross(r1, r2)

    R = np.concatenate((r1, r2, r3), 0)
    return s, R, t


def matrix2angle(R):
    """get three Euler angles from Rotation Matrix
    Args:
        R: (3,3). rotation matrix
    Returns:
        x: pitch
        y: yaw
        z: roll
    """
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])

    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    # rx, ry, rz = np.rad2deg(x), np.rad2deg(y), np.rad2deg(z)
    rx, ry, rz = x * 180 / np.pi, y * 180 / np.pi, z * 180 / np.pi
    return rx, ry, rz


def warp_affine_torchvision(
    img,
    matrix,
    image_size,
    rotation_ratio=0.0,  # Gardé pour compatibilité des anciens appels, mais ignoré
    border_value=0.0,
    border_mode="replicate",
    interpolation_value=v2.functional.InterpolationMode.NEAREST,
    device="cpu",
):
    """
    OPTIMIZED: Bypasses slow matrix decomposition and CPU trigonometry.
    Feeds the 2x3 affine matrix directly to Kornia for instant GPU rendering.
    """
    if isinstance(image_size, int):
        image_size = (image_size, image_size)

    # Convertir en tenseur si c'est un numpy array
    if isinstance(img, torch.Tensor):
        img_tensor = img.to(device).float()
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
    else:
        img_tensor = (
            torch.from_numpy(img).unsqueeze(0).permute(0, 3, 1, 2).float().to(device)
        )

    # Charger la matrice Numpy sur le GPU
    M_tensor = torch.from_numpy(matrix).float().unsqueeze(0).to(device)

    # Mapping des paramètres vers Kornia
    if interpolation_value == v2.functional.InterpolationMode.NEAREST:
        mode_kgm = "nearest"
    elif interpolation_value == v2.functional.InterpolationMode.BICUBIC:
        mode_kgm = "bicubic"
    else:
        mode_kgm = "bilinear"
    padding_mode_kgm = "border" if border_mode == "replicate" else "zeros"

    # Warping direct sur VRAM
    warped_img_tensor = kgm.warp_affine(
        img_tensor,
        M_tensor,
        dsize=image_size,
        mode=mode_kgm,
        padding_mode=padding_mode_kgm,
        align_corners=True,
    ).squeeze(0)

    # Restauration du type d'origine (clamp uint8 to prevent bicubic ringing wraparound — N-H20)
    if isinstance(img, torch.Tensor):
        if img.dtype == torch.uint8:
            warped_img_tensor = warped_img_tensor.clamp(0.0, 255.0)
        warped_img_tensor = warped_img_tensor.to(img.dtype)

    return warped_img_tensor


def umeyama(src, dst, estimate_scale):
    num = src.shape[0]
    dim = src.shape[1]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = np.dot(dst_demean.T, src_demean) / num
    d = np.ones((dim,), dtype=np.double)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1
    T = np.eye(dim + 1, dtype=np.double)
    # F-14: guard against zero variance (degenerate point cloud)
    var_sum = src_demean.var(axis=0).sum()
    if var_sum < 1e-10:
        return np.nan * T
    U, S, V = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.nan * T
    elif rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = np.dot(U, V)
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = np.dot(U, np.dot(np.diag(d), V))
            d[dim - 1] = s
    else:
        T[:dim, :dim] = np.dot(U, np.dot(np.diag(d), V))
    if estimate_scale:
        scale = 1.0 / src_demean.var(axis=0).sum() * np.dot(S, d)
    else:
        scale = 1.0
    T[:dim, dim] = dst_mean - scale * np.dot(T[:dim, :dim], src_mean.T)
    T[:dim, :dim] *= scale
    return T


def get_matrix(lmk, templates):
    if not np.all(np.isfinite(lmk)):
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if templates.shape[0] == 1:
        try:
            mat = umeyama(lmk, templates[0], True)[0:2, :]
        except np.linalg.LinAlgError:
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        if not np.all(np.isfinite(mat)):
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        return mat
    test_lmk = np.insert(lmk, 2, values=np.ones(5), axis=1)
    min_error = float("inf")
    best_matrix = None
    for i in np.arange(templates.shape[0]):
        try:
            matrix = umeyama(lmk, templates[i], True)[0:2, :]
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(matrix)):
            continue
        error = np.sum(
            np.sqrt(np.sum((np.dot(matrix, test_lmk.T).T - templates[i]) ** 2, axis=1))
        )
        if np.isfinite(error) and error < min_error:
            min_error, best_matrix = error, matrix
    if best_matrix is None:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return best_matrix


def align_crop(
    img, lmk, image_size, mode="arcfacemap", interpolation=v2.InterpolationMode.BILINEAR
):
    templates = get_arcface_template(image_size=image_size, mode=mode)

    matrix = get_matrix(lmk, templates)
    warped = warp_affine_torchvision(
        img,
        matrix,
        (image_size, image_size),
        rotation_ratio=57.2958,
        border_value=0.0,
        border_mode="replicate",
        interpolation_value=interpolation,
        device=img.device,
    )

    return warped, matrix


def get_arcface_template(image_size=112, mode="arcface112"):
    if mode == "arcface112":
        template = float(image_size) / 112.0 * arcface_src
    elif mode == "arcface128":
        factor = float(image_size) / 128.0
        template = arcface_src.copy() * factor
        template[:, :, 0] += factor * 8.0
    elif mode == "inswapper128":
        # Clean centered symmetric template matching legacy VisoMaster/Rope crop
        # scale (0.8877x relative to arcface128, vertical center 73.5/128 = 294/512)
        # without the legacy off-center left-eye axis-indexing skew. Preserves full
        # chin margin inside the default 10% border mask, FFHQ restorer eye scale,
        # and native InStyleSwapper256 framing.
        factor = float(image_size) / 128.0
        mean = arcface_src.mean(axis=1, keepdims=True)
        center = np.array([[[64.0, 73.5]]], dtype=np.float32)
        template = ((arcface_src - mean) * np.float32(0.8877) + center) * factor
    else:
        template = float(image_size) / 112.0 * src_map[112]

    return template


def _estimate_similarity_2d_batch(
    lmk: np.ndarray, templates: np.ndarray, *, strict: bool = False
) -> tuple[np.ndarray, int]:
    """Exact closed-form non-reflecting 2D Umeyama similarity across K templates.

    Mathematically identical to ``skimage.transform.SimilarityTransform`` in 2D
    without per-template Python loops or SVDs.
    """
    if not np.all(np.isfinite(lmk)):
        if strict:
            raise FaceAlignmentError("Expected five finite face landmarks")
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), 0

    P_raw = np.asarray(lmk, dtype=np.float64)  # (N, 2)
    Q_raw = np.asarray(templates, dtype=np.float64)  # (K, N, 2)
    src_mean = P_raw.mean(axis=0)  # (2,)
    P = P_raw - src_mean  # (N, 2)
    denom = float(np.sum(P * P))
    if not np.isfinite(denom) or denom <= 1e-12:
        if strict:
            raise FaceAlignmentError("Could not estimate a similarity transform")
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), 0

    dst_mean = Q_raw.mean(axis=1)  # (K, 2)
    Q = Q_raw - dst_mean[:, None, :]  # (K, N, 2)

    a = np.sum(Q[..., 0] * P[:, 0] + Q[..., 1] * P[:, 1], axis=1) / denom  # (K,)
    b = np.sum(Q[..., 1] * P[:, 0] - Q[..., 0] * P[:, 1], axis=1) / denom  # (K,)
    tx = dst_mean[:, 0] - (a * src_mean[0] - b * src_mean[1])
    ty = dst_mean[:, 1] - (b * src_mean[0] + a * src_mean[1])

    # Project source points for all K templates simultaneously: (K, N, 2)
    px = P_raw[None, :, 0]
    py = P_raw[None, :, 1]
    pred_x = a[:, None] * px - b[:, None] * py + tx[:, None]
    pred_y = b[:, None] * px + a[:, None] * py + ty[:, None]
    dx = pred_x - Q_raw[..., 0]
    dy = pred_y - Q_raw[..., 1]
    errors = np.sum(np.sqrt(dx * dx + dy * dy), axis=1)

    valid = (
        np.isfinite(a)
        & np.isfinite(b)
        & np.isfinite(tx)
        & np.isfinite(ty)
        & np.isfinite(errors)
    )
    if strict:
        valid &= np.hypot(a, b) > 1e-12
    if not np.any(valid):
        if strict:
            raise FaceAlignmentError("Could not estimate a similarity transform")
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), 0

    errors_masked = np.where(valid, errors, np.inf)
    min_index = int(np.argmin(errors_masked))
    M = np.array(
        [
            [a[min_index], -b[min_index], tx[min_index]],
            [b[min_index], a[min_index], ty[min_index]],
        ],
        dtype=np.float64,
    )
    return M, min_index


# lmk is prediction; src is template
def estimate_norm_arcface_template(lmk, src=arcface_src):
    assert lmk.shape == (5, 2)
    return _estimate_similarity_2d_batch(lmk, src)


class FaceAlignmentError(ValueError):
    """The detected landmarks could not be aligned to a face template."""


def estimate_face_similarity(lmk, template):
    if not (np.isfinite(lmk).all() and np.isfinite(template).all()):
        return None
    if hasattr(trans.SimilarityTransform, "from_estimate"):
        tform = trans.SimilarityTransform.from_estimate(lmk, template)
        if not tform:
            return None
    else:
        tform = trans.SimilarityTransform()
        if not tform.estimate(lmk, template):
            return None
    matrix = tform.params[0:2, :]
    if not np.isfinite(matrix).all() or not np.any(matrix[0, :2]):
        return None
    return tform


def estimate_safe_ffhq_similarity(
    lmk: np.ndarray,
    ffhq_kps: np.ndarray,
    *,
    max_mean_err: float = 20.0,
    min_scale: float = 0.65,
    max_scale: float = 1.60,
):
    """Estimate similarity transform from 5-pt crop landmarks to FFHQ_KPS, rejecting
    foreshortened profile templates or degenerate scales that distort ReF-LDM."""
    if (
        not isinstance(lmk, np.ndarray)
        or lmk.shape != (5, 2)
        or not np.all(np.isfinite(lmk))
    ):
        return None
    tform = estimate_face_similarity(lmk, ffhq_kps)
    if tform is None:
        return None
    scale = float(tform.scale)
    if not np.isfinite(scale) or scale < min_scale or scale > max_scale:
        return None
    m_mat = np.asarray(tform.params[0:2], dtype=np.float64)
    pred = lmk.astype(np.float64) @ m_mat[:, :2].T + m_mat[:, 2]
    mean_err = float(
        np.mean(np.linalg.norm(pred - np.asarray(ffhq_kps, dtype=np.float64), axis=1))
    )
    if not np.isfinite(mean_err) or mean_err > max_mean_err:
        return None
    return tform


@torch.no_grad()
def build_feathered_warp_valid_mask(
    src_h: int,
    src_w: int,
    m_inv: np.ndarray | torch.Tensor,
    dsize: tuple[int, int],
    *,
    inset: int = 2,
    feather: int = 8,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a [1, H_dst, W_dst] inverse-warped validity mask with an inward smoothstep ramp.

    Keeps the outer ``inset`` pixels and everything outside the source boundary at
    exact 0.0 (zero border-replicated pixel bleed), ramps smoothly 0 -> 1 strictly
    inward over ``feather`` pixels, and stays 1.0 in the interior.
    """
    if device is None:
        device = (
            m_inv.device if isinstance(m_inv, torch.Tensor) else torch.device("cpu")
        )
    min_dim = min(int(src_h), int(src_w))
    safe_inset = min(int(inset), max(0, (min_dim - 2) // 4))
    safe_feather = min(int(feather), max(1, (min_dim - 2 * safe_inset) // 4))

    y_idx = torch.arange(src_h, device=device, dtype=torch.float32)
    x_idx = torch.arange(src_w, device=device, dtype=torch.float32)
    dist_y = torch.minimum(y_idx, float(src_h - 1) - y_idx)
    dist_x = torch.minimum(x_idx, float(src_w - 1) - x_idx)

    ty = ((dist_y - float(safe_inset)) / float(safe_feather)).clamp(0.0, 1.0)
    tx = ((dist_x - float(safe_inset)) / float(safe_feather)).clamp(0.0, 1.0)
    ry = ty * ty * (3.0 - 2.0 * ty)
    rx = tx * tx * (3.0 - 2.0 * tx)
    src_mask = (ry.unsqueeze(1) * rx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)

    valid_mask = warp_affine_fast(
        src_mask,
        m_inv,
        dsize=(int(dsize[0]), int(dsize[1])),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return valid_mask.squeeze(0).clamp_(0.0, 1.0)


# lmk is prediction; src is template
def estimate_norm(lmk, image_size=112, mode="arcface112", *, strict=False):
    if lmk.shape != (5, 2):
        raise FaceAlignmentError("Expected five finite face landmarks")
    src = get_arcface_template(image_size=image_size, mode=mode)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _estimate_similarity_2d_batch(lmk, src, strict=strict)
    except FloatingPointError as exc:
        raise FaceAlignmentError("Could not estimate a similarity transform") from exc


def warp_face_by_bounding_box(img, bboxes, image_size=112):
    """
    OPTIMIZED: ROI-sliced GPU Warping via warp_affine_fast (avoids full-frame float32 cast/pad).
    """
    source_points = np.array(
        [
            [bboxes[0], bboxes[1]],
            [bboxes[2], bboxes[1]],
            [bboxes[0], bboxes[3]],
            [bboxes[2], bboxes[3]],
        ],
        dtype=np.float32,
    )
    target_points = np.array(
        [[0, 0], [image_size, 0], [0, image_size], [image_size, image_size]],
        dtype=np.float32,
    )
    M, _ = _estimate_similarity_2d_batch(source_points, target_points[None, :, :])

    src_h, src_w = int(img.shape[-2]), int(img.shape[-1])
    roi_info = compute_forward_warp_roi(M, src_h, src_w, image_size, image_size, pad=4)
    if roi_info is not None:
        rx1, ry1, rx2, ry2, M_roi = roi_info
        img_roi = img[..., ry1:ry2, rx1:rx2]
        img_b = img_roi.unsqueeze(0) if img_roi.dim() == 3 else img_roi
        img_warped = warp_affine_fast(
            img_b.float(),
            M_roi,
            dsize=(image_size, image_size),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)
    else:
        img_p = pad_image_by_size(img, image_size)
        img_b = img_p.unsqueeze(0) if img_p.dim() == 3 else img_p
        img_warped = warp_affine_fast(
            img_b.float(),
            M,
            dsize=(image_size, image_size),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)

    return _cast_warped_to_dtype(img_warped, img.dtype), M


def warp_face_by_face_landmark_5(
    img,
    kpss,
    image_size=112,
    mode="arcface112",
    interpolation=v2.InterpolationMode.NEAREST,
):
    """
    OPTIMIZED: GPU Warping using Kornia.
    """
    # pad image by image size
    img = pad_image_by_size(img, image_size)

    M, pose_index = estimate_norm(kpss, image_size, mode=mode, strict=True)

    if interpolation == v2.InterpolationMode.NEAREST:
        mode_kgm = "nearest"
    elif interpolation == v2.InterpolationMode.BICUBIC:
        mode_kgm = "bicubic"
    else:
        mode_kgm = "bilinear"

    roi_info = compute_forward_warp_roi(
        M, int(img.shape[-2]), int(img.shape[-1]), image_size, image_size, pad=4
    )
    if roi_info is not None:
        rx1, ry1, rx2, ry2, M_roi = roi_info
        src_slice = (
            img[:, ry1:ry2, rx1:rx2] if img.dim() == 3 else img[:, :, ry1:ry2, rx1:rx2]
        )
        img_b = src_slice.unsqueeze(0) if src_slice.dim() == 3 else src_slice
        M_use = M_roi
    else:
        img_b = img.unsqueeze(0) if img.dim() == 3 else img
        M_use = M

    img_warped = warp_affine_fast(
        img_b.float(),
        M_use,
        dsize=(image_size, image_size),
        mode=mode_kgm,
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)

    return _cast_warped_to_dtype(img_warped, img.dtype), M


def getRotationMatrix2D(center, output_size, scale, rotation, is_clockwise=True):
    scale_ratio = scale
    if not is_clockwise:
        rotation = -rotation
    rot = float(rotation) * np.pi / 180.0
    t1 = trans.SimilarityTransform(scale=scale_ratio)
    cx = center[0] * scale_ratio
    cy = center[1] * scale_ratio
    t2 = trans.SimilarityTransform(translation=(-1 * cx, -1 * cy))
    t3 = trans.SimilarityTransform(rotation=rot)
    t4 = trans.SimilarityTransform(translation=(output_size / 2, output_size / 2))
    t = t1 + t2 + t3 + t4
    M = t.params[0:2]

    return M


def invertAffineTransform(M):
    """
    t = trans.SimilarityTransform()
    t.params[0:2] = M
    IM = t.inverse.params[0:2, :]

    Returns a 2x3 affine matrix (the inverse), not the full 3x3 homogeneous form.
    All callers should receive and use a 2x3 matrix.
    """
    M_H = np.vstack([M, np.array([0, 0, 1])])
    IM = np.linalg.inv(M_H)

    # F-02: return only the 2x3 affine rows, not the full 3x3 homogeneous matrix
    return IM[0:2, :]


def compute_forward_warp_roi(
    M_2x3: np.ndarray,
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
    pad: int = 4,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Computes the tight source ROI [x1:x2, y1:y2] and shifted matrix for a forward affine warp.

    Given M_2x3 mapping source (src_w, src_h) -> destination (dst_w, dst_h), returns
    (x1, y1, x2, y2, M_roi) so warping src[:, y1:y2, x1:x2] with M_roi matches warping
    the full src with M_2x3 while avoiding full-frame float32 casts on HD/4K frames.
    Returns None if the transform is singular or the ROI is degenerate (< 2px).
    """
    if src_h < 2 or src_w < 2 or dst_h < 1 or dst_w < 1:
        return None
    M_arr = np.asarray(M_2x3[:2, :], dtype=np.float64)
    if not np.all(np.isfinite(M_arr)):
        return None
    try:
        M_inv = invertAffineTransform(M_arr)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(M_inv)):
        return None

    corners = np.array(
        [
            [0.0, 0.0],
            [float(dst_w - 1), 0.0],
            [0.0, float(dst_h - 1)],
            [float(dst_w - 1), float(dst_h - 1)],
        ],
        dtype=np.float64,
    )
    xs = M_inv[0, 0] * corners[:, 0] + M_inv[0, 1] * corners[:, 1] + M_inv[0, 2]
    ys = M_inv[1, 0] * corners[:, 0] + M_inv[1, 1] * corners[:, 1] + M_inv[1, 2]

    x1 = max(0, int(math.floor(float(np.min(xs)))) - pad)
    y1 = max(0, int(math.floor(float(np.min(ys)))) - pad)
    x2 = min(src_w, int(math.ceil(float(np.max(xs)))) + 1 + pad)
    y2 = min(src_h, int(math.ceil(float(np.max(ys)))) + 1 + pad)

    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None

    M_roi = M_arr.copy()
    M_roi[0, 2] += M_roi[0, 0] * x1 + M_roi[0, 1] * y1
    M_roi[1, 2] += M_roi[1, 0] * x1 + M_roi[1, 1] * y1
    return x1, y1, x2, y2, M_roi.astype(np.float32)


def compute_inverse_paste_roi(
    M_inv_2x3: np.ndarray,
    crop_h: int,
    crop_w: int,
    dst_h: int,
    dst_w: int,
    pad: int = 2,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Computes the tight destination ROI [x1:x2, y1:y2] and shifted matrix for inverse paste-back.

    Given M_inv_2x3 mapping crop (crop_w, crop_h) -> full frame (dst_w, dst_h), returns
    (x1, y1, x2, y2, M_local) so warping crop to dsize=(y2 - y1, x2 - x1) with M_local
    and compositing onto dst[:, y1:y2, x1:x2] matches a full-frame warp and blend.
    Returns None if completely off-screen or degenerate (< 2px).
    """
    if dst_h < 2 or dst_w < 2 or crop_h < 1 or crop_w < 1:
        return None
    M_arr = np.asarray(M_inv_2x3[:2, :], dtype=np.float64)
    if not np.all(np.isfinite(M_arr)):
        return None

    corners = np.array(
        [
            [0.0, 0.0],
            [float(crop_w - 1), 0.0],
            [0.0, float(crop_h - 1)],
            [float(crop_w - 1), float(crop_h - 1)],
        ],
        dtype=np.float64,
    )
    xs = M_arr[0, 0] * corners[:, 0] + M_arr[0, 1] * corners[:, 1] + M_arr[0, 2]
    ys = M_arr[1, 0] * corners[:, 0] + M_arr[1, 1] * corners[:, 1] + M_arr[1, 2]

    x1 = max(0, int(math.floor(float(np.min(xs)))) - pad)
    y1 = max(0, int(math.floor(float(np.min(ys)))) - pad)
    x2 = min(dst_w, int(math.ceil(float(np.max(xs)))) + 1 + pad)
    y2 = min(dst_h, int(math.ceil(float(np.max(ys)))) + 1 + pad)

    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None

    M_local = M_arr.copy()
    M_local[0, 2] -= x1
    M_local[1, 2] -= y1
    return x1, y1, x2, y2, M_local.astype(np.float32)


def compute_face_box_roi(
    frame_h: int,
    frame_w: int,
    bbox: np.ndarray | None = None,
    kps: np.ndarray | None = None,
    scale: float = 3.0,
    min_side: int = 128,
    extra_boxes: np.ndarray | None = None,
) -> tuple[int, int, int, int]:
    """Computes a generous clamped [x1, y1, x2, y2] ROI around a face bbox/keypoints."""
    xs_list: list[float] = []
    ys_list: list[float] = []
    if bbox is not None and np.asarray(bbox).size >= 4:
        b = np.asarray(bbox, dtype=np.float64).ravel()
        if np.all(np.isfinite(b[:4])):
            xs_list.extend([float(b[0]), float(b[2])])
            ys_list.extend([float(b[1]), float(b[3])])
    if kps is not None and np.asarray(kps).size >= 2:
        k = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
        finite = np.isfinite(k).all(axis=1)
        if finite.any():
            xs_list.extend([float(k[finite, 0].min()), float(k[finite, 0].max())])
            ys_list.extend([float(k[finite, 1].min()), float(k[finite, 1].max())])
    if extra_boxes is not None and np.asarray(extra_boxes).size >= 4:
        eb = np.asarray(extra_boxes, dtype=np.float64).reshape(
            -1, np.asarray(extra_boxes).shape[-1]
        )
        for row in eb:
            if np.all(np.isfinite(row[:4])):
                xs_list.extend([float(row[0]), float(row[2])])
                ys_list.extend([float(row[1]), float(row[3])])

    if not xs_list or not ys_list:
        return 0, 0, frame_w, frame_h

    min_x, max_x = min(xs_list), max(xs_list)
    min_y, max_y = min(ys_list), max(ys_list)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    side = max(max_x - min_x, max_y - min_y, float(min_side)) * float(scale)
    half = 0.5 * side

    x1 = max(0, int(math.floor(cx - half)))
    y1 = max(0, int(math.floor(cy - half)))
    x2 = min(frame_w, int(math.ceil(cx + half)))
    y2 = min(frame_h, int(math.ceil(cy + half)))

    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return 0, 0, frame_w, frame_h
    return x1, y1, x2, y2


def warp_face_by_bounding_box_for_landmark_68(img, bbox, input_size):
    """
    OPTIMIZED: ROI-sliced GPU Warping via warp_affine_fast (avoids full-frame float32 cast/pad).
    """
    bbox_span = float(np.subtract(bbox[2:], bbox[:2]).max())
    if not np.isfinite(bbox_span) or bbox_span <= 1e-6:
        bbox_span = max(float(input_size[0]), 1.0)
    scale = 195.0 / bbox_span
    translation = (256 - np.add(bbox[2:], bbox[:2]) * scale) * 0.5
    affine_matrix = np.array([[scale, 0, translation[0]], [0, scale, translation[1]]])

    src_h, src_w = int(img.shape[-2]), int(img.shape[-1])
    dst_h, dst_w = int(input_size[1]), int(input_size[0])
    roi_info = compute_forward_warp_roi(
        affine_matrix, src_h, src_w, dst_h, dst_w, pad=4
    )
    if roi_info is not None:
        rx1, ry1, rx2, ry2, M_roi = roi_info
        img_roi = img[..., ry1:ry2, rx1:rx2]
        img_b = img_roi.unsqueeze(0) if img_roi.dim() == 3 else img_roi
        crop_image = _cast_warped_to_dtype(
            warp_affine_fast(
                img_b.float(),
                M_roi,
                dsize=(dst_h, dst_w),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).squeeze(0),
            img.dtype,
        )
    else:
        img_p = pad_image_by_size(img, input_size[0])
        img_b = img_p.unsqueeze(0) if img_p.dim() == 3 else img_p
        crop_image = _cast_warped_to_dtype(
            warp_affine_fast(
                img_b.float(),
                affine_matrix,
                dsize=(dst_h, dst_w),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).squeeze(0),
            img.dtype,
        )

    # Post-processing (CLAHE on CPU if too dark, kept as original as it's a rare fallback)
    if torch.mean(crop_image.to(dtype=torch.float32)[0, :, :]) < 30:
        crop_np = crop_image.permute(1, 2, 0).to("cpu").numpy()
        clahe = cv2.createCLAHE(clipLimit=2)
        if crop_np.dtype == np.uint8:
            lab = cv2.cvtColor(crop_np, cv2.COLOR_RGB2Lab)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            rgb_eq = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        else:
            # OpenCV COLOR_RGB2Lab expects float32 in [0.0, 1.0], whereas crop_image is [0, 255].
            rgb_01 = np.clip(crop_np.astype(np.float32) / 255.0, 0.0, 1.0)
            lab = cv2.cvtColor(rgb_01, cv2.COLOR_RGB2Lab)
            L_u8 = (lab[:, :, 0] * 2.55).clip(0, 255).astype(np.uint8)
            L_eq = clahe.apply(L_u8)
            lab[:, :, 0] = L_eq.astype(lab.dtype) / 2.55
            rgb_eq = (
                np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0.0, 1.0) * 255.0
            ).astype(crop_np.dtype)
        crop_image = (
            torch.from_numpy(rgb_eq)
            .to(device=img.device, dtype=img.dtype)
            .permute(2, 0, 1)
        )

    return crop_image, affine_matrix


def warp_face_by_bounding_box_for_landmark_98(img, bbox_org, input_size):
    """
    ROI-sliced landmark-98 cropper: avoids padding the entire 4K frame in VRAM.
    Produces bit-identical pixels and coordinate metadata ``[h, w, bbox[1], bbox[0], add]``.
    """
    orig_h, orig_w = int(img.shape[1]), int(img.shape[2])
    pad_h = max(orig_h, int(input_size[0]))
    pad_w = max(orig_w, int(input_size[0]))

    bbox = bbox_org.copy()
    min_face = 20
    base_extend_range = [0.2, 0.3]
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]
    if bbox_width <= min_face or bbox_height <= min_face:
        return None, None
    add = int(max(bbox_width, bbox_height))

    bh = pad_h + 2 * add
    bw = pad_w + 2 * add

    bbox += add

    # Use the longer bbox side so narrow side-profile faces are not clipped vertically
    face_width = (1 + 2 * base_extend_range[0]) * max(bbox_width, bbox_height)
    center = [(bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2]

    # make the box square
    bbox[0] = center[0] - face_width // 2
    bbox[1] = center[1] - face_width // 2
    bbox[2] = center[0] + face_width // 2
    bbox[3] = center[1] + face_width // 2

    bbox = bbox.astype(np.int32)
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(bw, x2), min(bh, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None, None

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_h <= 0 or crop_w <= 0:
        return None, None

    # Map virtual padded-frame coordinates directly into original img coordinates
    ox1, oy1, ox2, oy2 = x1 - add, y1 - add, x2 - add, y2 - add
    sx1, sy1 = max(0, ox1), max(0, oy1)
    sx2, sy2 = min(orig_w, ox2), min(orig_h, oy2)
    if sx2 > sx1 and sy2 > sy1:
        crop_image = img[:, sy1:sy2, sx1:sx2]
        pad_l = sx1 - ox1
        pad_t = sy1 - oy1
        pad_r = ox2 - sx2
        pad_b = oy2 - sy2
        if pad_l or pad_r or pad_t or pad_b:
            crop_image = torch.nn.functional.pad(
                crop_image, (pad_l, pad_r, pad_t, pad_b), "constant", 0
            )
    else:
        crop_image = torch.zeros(
            (img.shape[0], crop_h, crop_w), dtype=img.dtype, device=img.device
        )

    h, w = (crop_image.size(dim=1), crop_image.size(dim=2))
    if h <= 0 or w <= 0:
        return None, None

    crop_image = v2.functional.resize(
        crop_image, [int(input_size[1]), int(input_size[0])], antialias=False
    )

    return crop_image, [h, w, bbox[1], bbox[0], add]


def create_bounding_box_from_face_landmark_106_98_68(face_landmark_106_98_68):
    min_x, min_y = np.min(face_landmark_106_98_68, axis=0)
    max_x, max_y = np.max(face_landmark_106_98_68, axis=0)
    # F-16: use int32 to avoid overflow for coordinates > 32767
    bounding_box = np.array([min_x, min_y, max_x, max_y]).astype(np.int32)
    return bounding_box


# Rigid eye-corner (canthus) midpoints sit ~3.0% of the eye-to-mouth height below
# the anatomical pupil/iris center expected by ArcFace/FFHQ templates. Measured
# empirically across 10 dense landmark models (68, 3d68, hrffa, 98, tufa98, orformer98,
# 106, 203, tufa314, 478) vs RetinaFace: mean +0.0316 +/- 0.0132 of vertical_len.
_EYE_CORNER_UPWARD_OFFSET_RATIO: float = 0.030


def _compensate_eye_corner_offset(
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    lip_left: np.ndarray,
    lip_right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift rigid eye-corner midpoints upward along the face's own mouth->eye axis.

    Because the offset vector is derived purely from (eye_center - mouth_center), it is
    strictly invariant to head roll, frame rotation / AutoRotate, face scale, and
    extreme side profiles where eye_dist collapses toward zero.
    """
    le = np.asarray(eye_left, dtype=np.float64)
    re = np.asarray(eye_right, dtype=np.float64)
    ll = np.asarray(lip_left, dtype=np.float64)
    lr = np.asarray(lip_right, dtype=np.float64)
    if not (
        np.all(np.isfinite(le))
        and np.all(np.isfinite(re))
        and np.all(np.isfinite(ll))
        and np.all(np.isfinite(lr))
    ):
        return eye_left, eye_right

    eye_center = 0.5 * (le + re)
    mouth_center = 0.5 * (ll + lr)
    up_vec = eye_center - mouth_center
    if float(np.hypot(up_vec[0], up_vec[1])) <= 1e-6:
        return eye_left, eye_right

    offset = up_vec * _EYE_CORNER_UPWARD_OFFSET_RATIO
    out_dtype = np.asarray(eye_left).dtype
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float32
    return (
        (le + offset).astype(out_dtype, copy=False),
        (re + offset).astype(out_dtype, copy=False),
    )


def convert_face_landmark_68_to_5(face_landmark_68, face_landmark_68_score):
    lm_idx = np.array([31, 37, 40, 43, 46, 49, 55], dtype=np.int32) - 1
    eye_left = np.mean(face_landmark_68[lm_idx[[1, 2]], :], 0)
    eye_right = np.mean(face_landmark_68[lm_idx[[3, 4]], :], 0)
    nose = face_landmark_68[lm_idx[0], :]
    lip_left = face_landmark_68[lm_idx[5], :]
    lip_right = face_landmark_68[lm_idx[6], :]
    eye_left, eye_right = _compensate_eye_corner_offset(
        eye_left, eye_right, lip_left, lip_right
    )
    face_landmark_5 = np.stack(
        [
            eye_left,  # left eye
            eye_right,  # right eye
            nose,  # nose
            lip_left,  # lip
            lip_right,  # lip
        ],
        axis=0,
    )

    if face_landmark_68_score is not None and np.any(face_landmark_68_score):
        scores_arr = np.asarray(face_landmark_68_score)
        if scores_arr.ndim == 1:
            face_landmark_5_score = np.array(
                [
                    np.mean(scores_arr[lm_idx[[1, 2]]]),  # left eye
                    np.mean(scores_arr[lm_idx[[3, 4]]]),  # right eye
                    scores_arr[lm_idx[0]],  # nose
                    scores_arr[lm_idx[5]],  # lip
                    scores_arr[lm_idx[6]],  # lip
                ],
                dtype=scores_arr.dtype,
            )
        else:
            face_landmark_5_score = np.stack(
                [
                    np.mean(scores_arr[lm_idx[[1, 2]], :], 0),  # left eye
                    np.mean(scores_arr[lm_idx[[3, 4]], :], 0),  # right eye
                    scores_arr[lm_idx[0], :],  # nose
                    scores_arr[lm_idx[5], :],  # lip
                    scores_arr[lm_idx[6], :],  # lip
                ],
                axis=0,
            )
    else:
        face_landmark_5_score = np.array([])

    return face_landmark_5, face_landmark_5_score


def convert_face_landmark_98_to_5(
    face_landmark_98, face_landmark_98_score, use_mean_eyes: bool = False
):
    nose = face_landmark_98[54]
    lip_left = face_landmark_98[76]
    lip_right = face_landmark_98[82]
    if use_mean_eyes:
        eye_left = np.mean(face_landmark_98[[60, 64]], axis=0)
        eye_right = np.mean(face_landmark_98[[68, 72]], axis=0)
        eye_left, eye_right = _compensate_eye_corner_offset(
            eye_left, eye_right, lip_left, lip_right
        )
    else:
        eye_left = face_landmark_98[96]
        eye_right = face_landmark_98[97]

    face_landmark_5 = np.array(
        [
            eye_left,  # eye left
            eye_right,  # eye-right
            nose,  # nose,
            lip_left,  # lip left
            lip_right,  # lip right
        ]
    )

    if face_landmark_98_score is not None and len(face_landmark_98_score) > 0:
        scores_arr = np.asarray(face_landmark_98_score)
        if use_mean_eyes:
            eye_left_score = np.mean(scores_arr[[60, 64]], axis=0)
            eye_right_score = np.mean(scores_arr[[68, 72]], axis=0)
        else:
            eye_left_score = scores_arr[96]
            eye_right_score = scores_arr[97]
        face_landmark_5_score = np.array(
            [
                eye_left_score,  # eye left
                eye_right_score,  # eye-right
                scores_arr[54],  # nose,
                scores_arr[76],  # lip left
                scores_arr[82],  # lip right
            ]
        )
    else:
        face_landmark_5_score = np.array([])

    return face_landmark_5, face_landmark_5_score


# TUFA's dense 314-point set. It is not a dataset topology, so these indices were
# recovered from the export fork's structure prompts: TUFA addresses a landmark by its
# anchor position in a canonical mean face, so an anchor that Prompt/shape_314.npz
# shares with Prompt/shape_98.npz is the same semantic point. The five below are exact
# (0.0000 px) anchor matches for WFLW 96/97/54/76/82, and running both graphs on the
# same crop puts the predicted pairs within 0.15 px of each other on the CPU EP and
# 0.05 px through the app's TensorRT path (a wrong pairing is ~87 px off, for scale).
LANDMARK_314_EYE_LEFT = 312
LANDMARK_314_EYE_RIGHT = 313
LANDMARK_314_NOSE_TIP = 154
LANDMARK_314_LIP_LEFT = 51
LANDMARK_314_LIP_RIGHT = 258
# Rigid eye corners, used only for the use_mean_eyes variant (outer + inner canthi).
LANDMARK_314_EYE_LEFT_CORNERS = [28, 126]  # WFLW 60 (outer), 64 (inner)
LANDMARK_314_EYE_RIGHT_CORNERS = [186, 283]  # WFLW 68 (inner), 72 (outer)


def convert_face_landmark_314_to_5(
    face_landmark_314: np.ndarray,
    face_landmark_314_score: np.ndarray,
    use_mean_eyes: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts 314-point dense landmarks to canonical 5-point ArcFace layout."""
    nose = face_landmark_314[LANDMARK_314_NOSE_TIP]
    lip_left = face_landmark_314[LANDMARK_314_LIP_LEFT]
    lip_right = face_landmark_314[LANDMARK_314_LIP_RIGHT]

    if use_mean_eyes:
        eye_left = np.mean(face_landmark_314[LANDMARK_314_EYE_LEFT_CORNERS], axis=0)
        eye_right = np.mean(face_landmark_314[LANDMARK_314_EYE_RIGHT_CORNERS], axis=0)
        eye_left, eye_right = _compensate_eye_corner_offset(
            eye_left, eye_right, lip_left, lip_right
        )
        eye_left_score = (
            np.mean(face_landmark_314_score[LANDMARK_314_EYE_LEFT_CORNERS])
            if len(face_landmark_314_score) > 0
            else 0.0
        )
        eye_right_score = (
            np.mean(face_landmark_314_score[LANDMARK_314_EYE_RIGHT_CORNERS])
            if len(face_landmark_314_score) > 0
            else 0.0
        )
    else:
        eye_left = face_landmark_314[LANDMARK_314_EYE_LEFT]
        eye_right = face_landmark_314[LANDMARK_314_EYE_RIGHT]
        eye_left_score = (
            face_landmark_314_score[LANDMARK_314_EYE_LEFT]
            if len(face_landmark_314_score) > 0
            else 0.0
        )
        eye_right_score = (
            face_landmark_314_score[LANDMARK_314_EYE_RIGHT]
            if len(face_landmark_314_score) > 0
            else 0.0
        )

    face_landmark_5 = np.array([eye_left, eye_right, nose, lip_left, lip_right])

    if len(face_landmark_314_score) > 0:
        face_landmark_5_score = np.array(
            [
                eye_left_score,
                eye_right_score,
                face_landmark_314_score[LANDMARK_314_NOSE_TIP],
                face_landmark_314_score[LANDMARK_314_LIP_LEFT],
                face_landmark_314_score[LANDMARK_314_LIP_RIGHT],
            ]
        )
    else:
        face_landmark_5_score = np.array([])

    return face_landmark_5, face_landmark_5_score


# GNM Landmark Regressor (GLR v4.0) 729-point topology -> canonical 5-point ArcFace
# anchors. Indices are derived directly from Google's official gnm_head.npz template
# (mesh vertex correspondences + mirror_indices symmetry table, verified 100% mirror-
# symmetric: 647..654 <-> 291..298, 547/557 <-> 176/186, 1 <-> 1, 510 <-> 135).
# Note: in viewer image coordinates, viewer-left is the subject's anatomical right eye.
LANDMARK_729_EYE_LEFT_IRIS = [647, 648, 649, 650, 651, 652, 653, 654]
LANDMARK_729_EYE_RIGHT_IRIS = [291, 292, 293, 294, 295, 296, 297, 298]
LANDMARK_729_NOSE_TIP = 1
LANDMARK_729_LIP_LEFT = 510
LANDMARK_729_LIP_RIGHT = 135
# Rigid eye corners (outer + inner canthi), used only for the use_mean_eyes variant.
LANDMARK_729_EYE_LEFT_CORNERS = [547, 557]  # outer, inner (viewer-left)
LANDMARK_729_EYE_RIGHT_CORNERS = [186, 176]  # inner, outer (viewer-right)


def convert_face_landmark_729_to_5(
    face_landmark_729: np.ndarray,
    face_landmark_729_score: np.ndarray,
    use_mean_eyes: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts GLR v4.0 729-point dense landmarks to canonical 5-point ArcFace layout."""
    nose = face_landmark_729[LANDMARK_729_NOSE_TIP]
    lip_left = face_landmark_729[LANDMARK_729_LIP_LEFT]
    lip_right = face_landmark_729[LANDMARK_729_LIP_RIGHT]

    if use_mean_eyes:
        eye_left = np.mean(face_landmark_729[LANDMARK_729_EYE_LEFT_CORNERS], axis=0)
        eye_right = np.mean(face_landmark_729[LANDMARK_729_EYE_RIGHT_CORNERS], axis=0)
        eye_left, eye_right = _compensate_eye_corner_offset(
            eye_left, eye_right, lip_left, lip_right
        )
        eye_left_score = (
            float(np.mean(face_landmark_729_score[LANDMARK_729_EYE_LEFT_CORNERS]))
            if len(face_landmark_729_score) > 0
            else 0.0
        )
        eye_right_score = (
            float(np.mean(face_landmark_729_score[LANDMARK_729_EYE_RIGHT_CORNERS]))
            if len(face_landmark_729_score) > 0
            else 0.0
        )
    else:
        eye_left = np.mean(face_landmark_729[LANDMARK_729_EYE_LEFT_IRIS], axis=0)
        eye_right = np.mean(face_landmark_729[LANDMARK_729_EYE_RIGHT_IRIS], axis=0)
        eye_left_score = (
            float(np.mean(face_landmark_729_score[LANDMARK_729_EYE_LEFT_IRIS]))
            if len(face_landmark_729_score) > 0
            else 0.0
        )
        eye_right_score = (
            float(np.mean(face_landmark_729_score[LANDMARK_729_EYE_RIGHT_IRIS]))
            if len(face_landmark_729_score) > 0
            else 0.0
        )

    face_landmark_5 = np.array([eye_left, eye_right, nose, lip_left, lip_right])

    if len(face_landmark_729_score) > 0:
        face_landmark_5_score = np.array(
            [
                eye_left_score,
                eye_right_score,
                face_landmark_729_score[LANDMARK_729_NOSE_TIP],
                face_landmark_729_score[LANDMARK_729_LIP_LEFT],
                face_landmark_729_score[LANDMARK_729_LIP_RIGHT],
            ]
        )
    else:
        face_landmark_5_score = np.array([])

    return face_landmark_5, face_landmark_5_score


def convert_face_landmark_106_to_5(face_landmark_106, use_mean_eyes: bool = False):
    nose = face_landmark_106[86]
    lip_left = face_landmark_106[52]
    lip_right = face_landmark_106[61]
    if use_mean_eyes:
        eye_left = np.mean(face_landmark_106[[35, 39]], axis=0)
        eye_right = np.mean(face_landmark_106[[89, 93]], axis=0)
        eye_left, eye_right = _compensate_eye_corner_offset(
            eye_left, eye_right, lip_left, lip_right
        )
    else:
        eye_left = face_landmark_106[38]
        eye_right = face_landmark_106[88]

    face_landmark_5 = np.array(
        [
            eye_left,  # eye left
            eye_right,  # eye-right
            nose,  # nose,
            lip_left,  # lip left
            lip_right,  # lip right
        ]
    )

    return face_landmark_5


def convert_face_landmark_203_to_5(face_landmark_203, use_mean_eyes=False):
    nose = face_landmark_203[201]  # Nose
    lip_left = face_landmark_203[48]  # Left lip corner
    lip_right = face_landmark_203[66]  # Right lip corner

    if use_mean_eyes:
        eye_left = np.mean(
            face_landmark_203[[0, 12]], axis=0
        )  # Rigid left eye corners (outer, inner)
        eye_right = np.mean(
            face_landmark_203[[24, 36]], axis=0
        )  # Rigid right eye corners (inner, outer)
        eye_left, eye_right = _compensate_eye_corner_offset(
            eye_left, eye_right, lip_left, lip_right
        )
    else:
        eye_left = face_landmark_203[197]  # Specific left eye point
        eye_right = face_landmark_203[198]  # Specific right eye point

    face_landmark_5 = np.array([eye_left, eye_right, nose, lip_left, lip_right])

    return face_landmark_5


def convert_face_landmark_478_to_5(face_landmark_478, use_mean_eyes=False):
    nose = face_landmark_478[4]  # Nose
    lip_left = face_landmark_478[61]  # Left lip corner
    lip_right = face_landmark_478[291]  # Right lip corner

    if use_mean_eyes:
        eye_left = np.mean(
            face_landmark_478[[33, 133]], axis=0
        )  # Rigid left eye corners (outer, inner)
        eye_right = np.mean(
            face_landmark_478[[362, 263]], axis=0
        )  # Rigid right eye corners (inner, outer)
        eye_left, eye_right = _compensate_eye_corner_offset(
            eye_left, eye_right, lip_left, lip_right
        )
    else:
        eye_left = face_landmark_478[468]  # Specific left eye point
        eye_right = face_landmark_478[473]  # Specific right eye point

    face_landmark_5 = np.array([eye_left, eye_right, nose, lip_left, lip_right])

    return face_landmark_5


def convert_face_landmark_x_to_5(pts, **kwargs):
    pts_score = kwargs.get("pts_score", [])
    use_mean_eyes = kwargs.get("use_mean_eyes", False)

    if pts.shape[0] == 5:
        return pts
    elif pts.shape[0] == 68:
        pt5, _ = convert_face_landmark_68_to_5(
            face_landmark_68=pts, face_landmark_68_score=pts_score
        )
    elif pts.shape[0] == 98:
        pt5, _ = convert_face_landmark_98_to_5(
            face_landmark_98=pts,
            face_landmark_98_score=pts_score,
            use_mean_eyes=use_mean_eyes,
        )
    elif pts.shape[0] == 314:
        pt5, _ = convert_face_landmark_314_to_5(
            face_landmark_314=pts,
            face_landmark_314_score=pts_score,
            use_mean_eyes=use_mean_eyes,
        )
    elif pts.shape[0] == 729:
        pt5, _ = convert_face_landmark_729_to_5(
            face_landmark_729=pts,
            face_landmark_729_score=pts_score,
            use_mean_eyes=use_mean_eyes,
        )
    elif pts.shape[0] == 106:
        pt5 = convert_face_landmark_106_to_5(
            face_landmark_106=pts, use_mean_eyes=use_mean_eyes
        )
    elif pts.shape[0] == 203:
        pt5 = convert_face_landmark_203_to_5(
            face_landmark_203=pts, use_mean_eyes=use_mean_eyes
        )
    elif pts.shape[0] == 478:
        pt5 = convert_face_landmark_478_to_5(
            face_landmark_478=pts, use_mean_eyes=use_mean_eyes
        )
    else:
        raise ValueError(f"Unknow shape: {pts.shape}")

    return pt5


def test_bbox_landmarks(img, bbox, kpss, caption="image", show_kpss_label=False):
    image = img.permute(1, 2, 0).to("cpu").numpy().copy()
    if len(bbox) > 0:
        box = bbox.astype(int)
        color = (255, 0, 0)
        cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), color, 2)

    if len(kpss) > 0:
        for i in range(kpss.shape[0]):
            kps = kpss[i].astype(int)
            color = (0, 0, 255)
            cv2.circle(image, (kps[0], kps[1]), 1, color, 2)
            text = None
            if show_kpss_label:
                if kpss.shape[0] == 5:
                    match i:
                        case 0:
                            text = "LE"
                        case 1:
                            text = "RE"
                        case 2:
                            text = "NO"
                        case 3:
                            text = "LM"
                        case 4:
                            text = "RM"
                else:
                    text = str(i)

                image = cv2.putText(
                    image,
                    text,
                    (kps[0], kps[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                    False,
                )

    cv2.imshow(caption, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def test_multi_bbox_landmarks(
    img, bboxes, kpss, caption="image", show_kpss_label=False
):
    if len(bboxes) > 0 and len(kpss) > 0:
        for i in range(np.array(kpss).shape[0]):
            test_bbox_landmarks(
                img,
                bboxes[i],
                kpss[i],
                caption=caption,
                show_kpss_label=show_kpss_label,
            )
    elif len(bboxes) > 0:
        for i in range(np.array(bboxes).shape[0]):
            test_bbox_landmarks(
                img, bboxes[i], [], caption=caption, show_kpss_label=show_kpss_label
            )
    elif len(kpss) > 0:
        for i in range(np.array(kpss).shape[0]):
            test_bbox_landmarks(
                img, [], kpss[i], caption=caption, show_kpss_label=show_kpss_label
            )


def detect_img_color(img):
    frame = img.permute(1, 2, 0)

    b = frame[:, :, :1]
    g = frame[:, :, 1:2]
    r = frame[:, :, 2:]

    # computing the mean
    b_mean = torch.mean(b.to(float))
    g_mean = torch.mean(g.to(float))
    r_mean = torch.mean(r.to(float))

    # displaying the most prominent color
    if b_mean > g_mean and b_mean > r_mean:
        return "BGR"
    elif g_mean > r_mean and g_mean > b_mean:
        return "GBR"

    return "RGB"


def get_face_orientation(face_size, lmk):
    if (
        not np.isfinite(face_size)
        or face_size <= 0
        or lmk.shape != (5, 2)
        or not np.isfinite(lmk).all()
    ):
        return None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            template = (float(face_size) / 112.0) * arcface_src[0]
            tform = estimate_face_similarity(lmk, template)
    except (FloatingPointError, np.linalg.LinAlgError):
        return None
    return np.rad2deg(tform.rotation) if tform is not None else None


def rgb_to_yuv(image, normalize=False):
    """
    Convert an RGB image to YUV.
    Args:
        image (torch.Tensor): The input image tensor in RGB format (C, H, W) with values in the range [0, 255].
    Returns:
        torch.Tensor: The image tensor in YUV format (C, H, W).
    """
    if normalize:
        # Ensure the image is in the range [0, 1]
        image = torch.div(image, 255.0)

    # F-09: use module-level constant matrix, moved to device on demand
    conversion_matrix = _RGB_TO_YUV.to(device=image.device, dtype=image.dtype)

    # Apply the conversion matrix
    yuv_image = torch.tensordot(
        image.permute(1, 2, 0), conversion_matrix.T, dims=1
    ).permute(2, 0, 1)

    return yuv_image


def yuv_to_rgb(image, normalize=False):
    """
    Convert a YUV image to RGB.
    Args:
        image (torch.Tensor): The input image tensor in YUV format (C, H, W) with values in the range [0, 1].
    Returns:
        torch.Tensor: The image tensor in RGB format (C, H, W).
    """
    # F-09: use module-level constant matrix, moved to device on demand
    conversion_matrix = _YUV_TO_RGB.to(device=image.device, dtype=image.dtype)

    # Apply the conversion matrix
    rgb_image = torch.tensordot(
        image.permute(1, 2, 0), conversion_matrix.T, dims=1
    ).permute(2, 0, 1)

    # Ensure the image is in the range [0, 1]
    rgb_image = torch.clamp(rgb_image, 0, 1)

    if normalize:
        rgb_image = torch.mul(rgb_image, 255.0)

    return rgb_image


def rgb_to_lab(rgb: torch.Tensor, normalize: bool = False) -> torch.Tensor:
    """
    Converts an RGB image to LAB color space.
    OPTIMIZED: Replaced manual PyTorch math with Kornia's fused CUDA kernels.
    Expects (C, H, W) or (B, C, H, W).
    """
    if normalize:
        rgb = rgb / 255.0

    # Ensure batch dimension exists for Kornia
    if rgb.dim() == 3:
        rgb = rgb.unsqueeze(0)
        lab = kc.rgb_to_lab(rgb).squeeze(0)
    else:
        lab = kc.rgb_to_lab(rgb)

    return lab


def lab_to_rgb(lab: torch.Tensor, normalize: bool = False) -> torch.Tensor:
    """
    Converts a LAB image to RGB color space.
    OPTIMIZED: Replaced manual PyTorch math with Kornia's fused CUDA kernels.
    Expects (C, H, W) or (B, C, H, W).
    """
    # Ensure batch dimension exists for Kornia
    if lab.dim() == 3:
        lab = lab.unsqueeze(0)
        rgb = kc.lab_to_rgb(lab).squeeze(0)
    else:
        rgb = kc.lab_to_rgb(lab)

    if normalize:
        rgb = rgb * 255.0

    return rgb


def rgb_to_hsv(image):
    device = (
        image.device
    )  # Ensure operations happen on the same device as the input image

    # Convert image to float if needed
    image = image.float() / 255.0 if image.dtype == torch.uint8 else image.float()

    r, g, b = image[0], image[1], image[2]  # Split the RGB channels

    max_val, _ = torch.max(
        image, dim=0
    )  # Max value per pixel across RGB channels, shape [512, 512]
    min_val, _ = torch.min(
        image, dim=0
    )  # Min value per pixel across RGB channels, shape [512, 512]
    delta = max_val - min_val  # Difference between max and min, shape [512, 512]

    # Initialize Hue, Saturation, and Value tensors as float32
    h = torch.zeros_like(max_val, dtype=torch.float32).to(device)
    s = torch.zeros_like(max_val, dtype=torch.float32).to(device)
    v = max_val  # Value is max_val (no need to change dtype)

    # Avoid division by zero: only compute where delta != 0
    mask = delta != 0

    # Hue calculation based on which color channel is the maximum
    r_mask = max_val == r
    g_mask = max_val == g
    b_mask = max_val == b

    h[mask & r_mask] = ((g - b) / delta % 6)[mask & r_mask]
    h[mask & g_mask] = (((b - r) / delta) + 2)[mask & g_mask]
    h[mask & b_mask] = (((r - g) / delta) + 4)[mask & b_mask]

    h = h * 60.0  # Scale hue to [0, 360] range
    h = h / 360.0  # Normalize hue to [0, 1]

    # Saturation calculation: only compute where max_val != 0
    s[max_val != 0] = (delta / max_val)[max_val != 0]

    # Stack the HSV channels together
    hsv_image = torch.stack([h, s, v], dim=0)

    return hsv_image


def hsv_to_rgb(hsv_image):
    device = (
        hsv_image.device
    )  # Ensure operations happen on the same device as the input image

    h, s, v = hsv_image[0], hsv_image[1], hsv_image[2]  # Split the HSV channels

    h = h * 360.0  # Convert hue back to [0, 360] range

    c = v * s  # Chroma
    x = c * (1 - torch.abs((h / 60.0) % 2 - 1))  # Second largest component of the color
    m = v - c  # Match value

    # Initialize r, g, b with zeros
    r = torch.zeros_like(h, device=device)
    g = torch.zeros_like(h, device=device)
    b = torch.zeros_like(h, device=device)

    # Conditions for different hue ranges
    h1 = (0 <= h) & (h < 60)
    h2 = (60 <= h) & (h < 120)
    h3 = (120 <= h) & (h < 180)
    h4 = (180 <= h) & (h < 240)
    h5 = (240 <= h) & (h < 300)
    h6 = (300 <= h) & (h < 360)

    # Apply the color transformation logic based on hue ranges
    r[h1] = c[h1]
    g[h1] = x[h1]
    b[h1] = 0

    r[h2] = x[h2]
    g[h2] = c[h2]
    b[h2] = 0

    r[h3] = 0
    g[h3] = c[h3]
    b[h3] = x[h3]

    r[h4] = 0
    g[h4] = x[h4]
    b[h4] = c[h4]

    r[h5] = x[h5]
    g[h5] = 0
    b[h5] = c[h5]

    r[h6] = c[h6]
    g[h6] = 0
    b[h6] = x[h6]

    # Add m to match the value and scale the RGB channels back to [0, 1]
    r = r + m
    g = g + m
    b = b + m

    # Stack the RGB channels together
    rgb_image = torch.stack([r, g, b], dim=0)

    return rgb_image


def sharpen(img):
    device = img.device  # Ensure we use the same device

    # Convert img to float and normalize it
    img = img.float() / 255.0

    # Gaussian smoothing using PyTorch's functional API (approximation of Gaussian blur)
    # F-07: pass sigma as keyword arg; the first positional param is sigma, second is kernel_size
    gauss_kernel = get_gaussian_kernel(sigma=1.5, kernel_size=5).to(
        device
    )  # Create a Gaussian kernel for blurring
    img = img.unsqueeze(0)  # Add batch dimension for convolution
    gauss_out = torch.nn.functional.conv2d(
        img, gauss_kernel, padding=2, groups=img.size(1)
    )
    gauss_out = gauss_out.squeeze(0)  # Remove batch dimension

    alpha = 1.5
    img_out = (img.squeeze(0) - gauss_out) * alpha + img.squeeze(0)

    # Clamp values between 0 and 1, then scale back to [0, 255]
    img_out = torch.clamp(img_out, 0.0, 1.0) * 255.0

    return img_out.to(torch.uint8)


def get_gaussian_kernel(sigma: float, kernel_size: int = 5) -> torch.Tensor:
    """
    Create a 2D Gaussian kernel for convolution.
    OPTIMIZED: Thread-safe caching added to prevent re-allocating
    the mathematical kernel tensor on every sharpen pass.
    """
    cache_key = (float(sigma), int(kernel_size))

    with _gaussian_kernel_lock:
        cached = _gaussian_kernel_cache.get(cache_key)
        if cached is not None:
            _gaussian_kernel_cache.move_to_end(cache_key)
            return cached

    coords = torch.arange(kernel_size, dtype=torch.float32)
    coords -= (kernel_size - 1) / 2.0

    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()

    g_kernel = torch.outer(g, g)
    g_kernel = g_kernel.unsqueeze(0).unsqueeze(0)  # Make it 4D for convolution
    final_kernel = g_kernel.expand(
        3, 1, kernel_size, kernel_size
    )  # Apply to each channels

    with _gaussian_kernel_lock:
        if cache_key in _gaussian_kernel_cache:
            _gaussian_kernel_cache.move_to_end(cache_key)
        else:
            if len(_gaussian_kernel_cache) >= _GAUSSIAN_KERNEL_CACHE_MAX:
                _gaussian_kernel_cache.popitem(last=False)
            _gaussian_kernel_cache[cache_key] = final_kernel

    return final_kernel


# Live Portrait
# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_pt2_from_pt101(pt101, use_lip=True):
    """
    parsing the 2 points according to the 101 points, which cancels the roll
    """
    # the former version use the eye center, but it is not robust, now use interpolation
    pt_left_eye = np.mean(pt101[[39, 42, 45, 48]], axis=0)  # left eye center
    pt_right_eye = np.mean(pt101[[51, 54, 57, 60]], axis=0)  # right eye center

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt101[75] + pt101[81]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt98(pt98, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to the 98 points, which cancels the roll
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(
            pt98[[60, 64]], axis=0
        )  # Rigid left eye corners (outer, inner)
        pt_right_eye = np.mean(
            pt98[[68, 72]], axis=0
        )  # Rigid right eye corners (inner, outer)
    else:
        pt_left_eye = pt98[96]  # Specific left eye point
        pt_right_eye = pt98[97]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt98[76] + pt98[82]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_pt2_from_pt106(pt106, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to the 106 points, which cancels the roll
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(
            pt106[[35, 39]], axis=0
        )  # Rigid left eye corners (outer, inner)
        pt_right_eye = np.mean(
            pt106[[89, 93]], axis=0
        )  # Rigid right eye corners (inner, outer)
    else:
        pt_left_eye = pt106[38]  # Specific left eye point
        pt_right_eye = pt106[88]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt106[52] + pt106[61]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_pt2_from_pt203(pt203, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to the 203 points, which cancels the roll
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(
            pt203[[0, 12]], axis=0
        )  # Rigid left eye corners (outer, inner)
        pt_right_eye = np.mean(
            pt203[[24, 36]], axis=0
        )  # Rigid right eye corners (inner, outer)
    else:
        pt_left_eye = pt203[197]  # Specific left eye point
        pt_right_eye = pt203[198]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt203[48] + pt203[66]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt478(pt478, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to the 478 points, which cancels the roll
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(
            pt478[[33, 133]], axis=0
        )  # Rigid left eye corners (outer, inner)
        pt_right_eye = np.mean(
            pt478[[362, 263]], axis=0
        )  # Rigid right eye corners (inner, outer)
    else:
        pt_left_eye = pt478[468]  # Specific left eye point
        pt_right_eye = pt478[473]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt478[61] + pt478[291]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt314(pt314, use_lip=True, use_mean_eyes=False):
    """
    parsing the 2 points according to TUFA's dense 314 points, which cancels the roll

    Indices come from the anchor correspondence documented above
    convert_face_landmark_314_to_5. Without this branch parse_pt2_from_pt_x would fall
    into its ``shape[0] > 101`` case and read the first 101 points as if they were the
    101-point topology, which for this x-sorted set is the left third of the face.
    """
    if use_mean_eyes:
        pt_left_eye = np.mean(pt314[LANDMARK_314_EYE_LEFT_CORNERS], axis=0)
        pt_right_eye = np.mean(pt314[LANDMARK_314_EYE_RIGHT_CORNERS], axis=0)
    else:
        pt_left_eye = pt314[LANDMARK_314_EYE_LEFT]  # Specific left eye point
        pt_right_eye = pt314[LANDMARK_314_EYE_RIGHT]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (
            pt314[LANDMARK_314_LIP_LEFT] + pt314[LANDMARK_314_LIP_RIGHT]
        ) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt729(pt729, use_lip=True, use_mean_eyes=False):
    """Parse 2 roll-cancelling reference points from GLR v4.0's 729-point topology."""
    if use_mean_eyes:
        pt_left_eye = np.mean(pt729[LANDMARK_729_EYE_LEFT_CORNERS], axis=0)
        pt_right_eye = np.mean(pt729[LANDMARK_729_EYE_RIGHT_CORNERS], axis=0)
    else:
        pt_left_eye = np.mean(pt729[LANDMARK_729_EYE_LEFT_IRIS], axis=0)
        pt_right_eye = np.mean(pt729[LANDMARK_729_EYE_RIGHT_IRIS], axis=0)

    if use_lip:
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (
            pt729[LANDMARK_729_LIP_LEFT] + pt729[LANDMARK_729_LIP_RIGHT]
        ) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt68(pt68, use_lip=True):
    """
    parsing the 2 points according to the 68 points, which cancels the roll
    """
    lm_idx = np.array([31, 37, 40, 43, 46, 49, 55], dtype=np.int32) - 1
    if use_lip:
        pt5 = np.stack(
            [
                np.mean(pt68[lm_idx[[1, 2]], :], 0),  # left eye
                np.mean(pt68[lm_idx[[3, 4]], :], 0),  # right eye
                pt68[lm_idx[0], :],  # nose
                pt68[lm_idx[5], :],  # lip
                pt68[lm_idx[6], :],  # lip
            ],
            axis=0,
        )

        pt2 = np.stack([(pt5[0] + pt5[1]) / 2, (pt5[3] + pt5[4]) / 2], axis=0)
    else:
        pt2 = np.stack(
            [
                np.mean(pt68[lm_idx[[1, 2]], :], 0),  # left eye
                np.mean(pt68[lm_idx[[3, 4]], :], 0),  # right eye
            ],
            axis=0,
        )

    return pt2


def parse_pt2_from_pt5(pt5, use_lip=True):
    """
    parsing the 2 points according to the 5 points, which cancels the roll
    """
    pt_left_eye = pt5[0]  # Specific left eye point
    pt_right_eye = pt5[1]  # Specific right eye point

    if use_lip:
        # use lip
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pt5[3] + pt5[4]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    else:
        pt2 = np.stack([pt_left_eye, pt_right_eye], axis=0)

    return pt2


def parse_pt2_from_pt9(pt9, use_lip=True):
    """
    parsing the 2 points according to the 9 points, which cancels the roll
    ['right eye right', 'right eye left', 'left eye right', 'left eye left', 'nose tip', 'lip right', 'lip left', 'upper lip', 'lower lip']
    """
    if use_lip:
        pt2 = np.stack(
            [
                (pt9[2] + pt9[3]) / 2,  # eye center (left+right eye avg)
                (pt9[5] + pt9[6]) / 2,  # lip center
            ],
            axis=0,
        )
    else:
        pt2 = np.stack(
            [
                (pt9[2] + pt9[3]) / 2,
                (pt9[0] + pt9[1]) / 2,
            ],
            axis=0,
        )

    return pt2


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_pt2_from_pt_x(pts, use_lip=True, use_mean_eyes=False):
    if pts.shape[0] == 101:
        pt2 = parse_pt2_from_pt101(pts, use_lip=use_lip)
    elif pts.shape[0] == 106:
        pt2 = parse_pt2_from_pt106(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 68:
        pt2 = parse_pt2_from_pt68(pts, use_lip=use_lip)
    elif pts.shape[0] == 5:
        pt2 = parse_pt2_from_pt5(pts, use_lip=use_lip)
    elif pts.shape[0] == 203:
        pt2 = parse_pt2_from_pt203(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 98:
        pt2 = parse_pt2_from_pt98(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 478:
        pt2 = parse_pt2_from_pt478(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 314:
        pt2 = parse_pt2_from_pt314(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] == 729:
        pt2 = parse_pt2_from_pt729(pts, use_lip=use_lip, use_mean_eyes=use_mean_eyes)
    elif pts.shape[0] > 101:
        # take the first 101 points
        pt2 = parse_pt2_from_pt101(pts[:101], use_lip=use_lip)
    elif pts.shape[0] == 9:
        pt2 = parse_pt2_from_pt9(pts, use_lip=use_lip)
    else:
        raise Exception(f"Unknow shape: {pts.shape}")

    if not use_lip:
        # NOTE: to compile with the latter code, need to rotate the pt2 90 degrees clockwise manually
        v = pt2[1] - pt2[0]
        pt2[1, 0] = pt2[0, 0] - v[1]
        pt2[1, 1] = pt2[0, 1] + v[0]

    return pt2


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_rect_from_landmark(
    pts,
    scale=1.5,
    need_square=True,
    vx_ratio=0,
    vy_ratio=0,
    use_deg_flag=False,
    **kwargs,
):
    """parsing center, size, angle from 101/68/5/x landmarks
    vx_ratio: the offset ratio along the pupil axis x-axis, multiplied by size
    vy_ratio: the offset ratio along the pupil axis y-axis, multiplied by size, which is used to contain more forehead area

    judge with pts.shape
    """
    pt2 = parse_pt2_from_pt_x(
        pts,
        use_lip=kwargs.get("use_lip", True),
        use_mean_eyes=kwargs.get("use_mean_eyes", False),
    )

    uy = pt2[1] - pt2[0]
    norm_uy = np.linalg.norm(uy)
    if norm_uy <= 1e-3:
        uy = np.array([0, 1], dtype=np.float32)
    else:
        uy /= norm_uy
    ux = np.array((uy[1], -uy[0]), dtype=np.float32)

    # the rotation degree of the x-axis, the clockwise is positive, the counterclockwise is negative (image coordinate system)
    # print(uy)
    # print(ux)
    # F-15: clamp acos argument to [-1, 1] to prevent domain errors from floating-point drift
    angle = acos(max(-1.0, min(1.0, ux[0])))
    if ux[1] < 0:
        angle = -angle

    # rotation matrix
    M = np.array([ux, uy])

    # calculate the size which contains the angle degree of the bbox, and the center
    center0 = np.mean(pts, axis=0)
    rpts = (pts - center0) @ M.T  # (M @ P.T).T = P @ M.T
    lt_pt = np.min(rpts, axis=0)
    rb_pt = np.max(rpts, axis=0)

    # Models without forehead points (68, 98, 314, 5) stop at the eyebrows.
    # Synthesize the missing upper forehead bounds so crop scale and vertical
    # centering align identically with full-head 203 models.
    num_pts = pts.shape[0]
    if num_pts in (5, 68, 98, 314):
        # pt2 in rotated coordinates
        r_pt2 = (pt2 - center0) @ M.T
        eye_lip_dist = float(r_pt2[1, 1] - r_pt2[0, 1])
        # Extrapolate forehead upward from eye line by 0.65x eye-lip distance
        forehead_y = float(r_pt2[0, 1] - 0.65 * eye_lip_dist)
        lt_pt[1] = min(lt_pt[1], forehead_y)

    center1 = (lt_pt + rb_pt) / 2

    size = rb_pt - lt_pt
    if need_square:
        m = max(size[0], size[1])
        size[0] = m
        size[1] = m

    size *= scale  # scale size
    center = (
        center0 + ux * center1[0] + uy * center1[1]
    )  # counterclockwise rotation, equivalent to M.T @ center1.T
    center = (
        center + ux * (vx_ratio * size) + uy * (vy_ratio * size)
    )  # considering the offset in vx and vy direction

    if use_deg_flag:
        angle = degrees(angle)

    return center, size, angle


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def parse_bbox_from_landmark(pts, **kwargs):
    center, size, angle = parse_rect_from_landmark(pts, **kwargs)
    cx, cy = center
    w, h = size

    # calculate the vertex positions before rotation
    bbox = np.array(
        [
            [cx - w / 2, cy - h / 2],  # left, top
            [cx + w / 2, cy - h / 2],
            [cx + w / 2, cy + h / 2],  # right, bottom
            [cx - w / 2, cy + h / 2],
        ],
        dtype=np.float32,
    )

    # construct rotation matrix
    bbox_rot = bbox.copy()
    R = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.float32,
    )

    # calculate the relative position of each vertex from the rotation center, then rotate these positions, and finally add the coordinates of the rotation center
    bbox_rot = (bbox_rot - center) @ R.T + center

    return {
        "center": center,  # 2x1
        "size": size,  # scalar
        "angle": angle,  # rad, counterclockwise
        "bbox": bbox,  # 4x2
        "bbox_rot": bbox_rot,  # 4x2
    }


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
def _estimate_similar_transform_from_pts(
    pts: np.ndarray,
    dsize: int,
    scale: float = 1.5,
    vx_ratio: float = 0.0,
    vy_ratio: float = -0.1,
    flag_do_rot: bool = True,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the affine matrix of the cropped image from sparse landmark points.
    M_INV transforms from the original image to the crop; M transforms from crop to original.

    Args:
        pts: Landmark array of shape (N, 2).
        dsize: Target crop dimension (height and width in pixels).
        scale: Bounding box scale multiplier (higher value captures more surroundings).
        vx_ratio: Horizontal shift ratio along the pupil axis.
        vy_ratio: Vertical shift ratio along the pupil axis.
        flag_do_rot: If True, rotates the crop to upright eye orientation.
        **kwargs: Forwarded to parse_rect_from_landmark (e.g. use_lip, use_mean_eyes).

    Returns:
        tuple[np.ndarray, np.ndarray]: (M_INV, M) affine transformation matrices of shape (2, 3).
    """
    pts_arr = np.asarray(pts)
    if pts_arr.size == 0 or not np.all(np.isfinite(pts_arr)):
        raise ValueError(
            "Non-finite or empty landmarks in _estimate_similar_transform_from_pts"
        )

    center, size, angle = parse_rect_from_landmark(
        pts,
        scale=scale,
        vx_ratio=vx_ratio,
        vy_ratio=vy_ratio,
        use_lip=kwargs.get("use_lip", True),
        use_mean_eyes=kwargs.get("use_mean_eyes", False),
    )

    if not np.isfinite(size[0]) or float(size[0]) <= 1e-6:
        raise ValueError(
            "Degenerate landmark scale in _estimate_similar_transform_from_pts"
        )

    s = dsize / size[0]  # scale
    tgt_center = np.array(
        [dsize / 2.0, dsize / 2.0], dtype=np.float32
    )  # center of dsize

    if flag_do_rot:
        costheta, sintheta = cos(angle), sin(angle)
        cx, cy = center[0], center[1]  # ori center
        tcx, tcy = tgt_center[0], tgt_center[1]  # target center

        # need to infer
        M_INV = np.array(
            [
                [s * costheta, s * sintheta, tcx - s * (costheta * cx + sintheta * cy)],
                [
                    -s * sintheta,
                    s * costheta,
                    tcy - s * (-sintheta * cx + costheta * cy),
                ],
            ],
            dtype=np.float32,
        )
    else:
        M_INV = np.array(
            [
                [s, 0.0, tgt_center[0] - s * center[0]],
                [0.0, s, tgt_center[1] - s * center[1]],
            ],
            dtype=np.float32,
        )

    M_INV_H = np.vstack([M_INV, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
    M = np.linalg.inv(M_INV_H)

    # M_INV is from the original image to the cropped image, M is from the cropped image to the original image
    return M_INV, M[:2, ...]


@torch.no_grad()
def warp_face_by_face_landmark_x(
    img: torch.Tensor,
    pts: np.ndarray,
    **kwargs: Any,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """
    Affine face crop using Kornia GPU warping based on arbitrary landmark topologies.
    Pops consumed arguments to eliminate keyword collision in downstream matrix estimation.

    Args:
        img: Input image tensor of shape (C, H, W).
        pts: Landmark array of shape (N, 2).
        **kwargs: Optional cropping arguments:
            - dsize (int): Output crop size in pixels (default: 224).
            - scale (float): Bounding box scale multiplier (default: 1.5).
            - vy_ratio (float): Vertical center offset ratio (default: -0.1).
            - vx_ratio (float): Horizontal center offset ratio (default: 0.0).
            - flag_do_rot (bool): Whether to rotate crop to eye axis (default: True).
            - padding_mode (str): Kornia out-of-bounds fill mode ('zeros' or 'border').
            - use_mean_eyes (bool): Average eye points for rotation axis.
            - use_lip (bool): Use lips for vertical orientation axis.

    Returns:
        tuple[torch.Tensor, np.ndarray, np.ndarray]: (warped_img, M_o2c, M_c2o)
    """
    # Pop consumed arguments to prevent duplicate keyword conflicts in _estimate_similar_transform_from_pts
    transform_kwargs = dict(kwargs)
    dsize: int = int(transform_kwargs.pop("dsize", 224))
    scale: float = float(transform_kwargs.pop("scale", 1.5))
    vy_ratio: float = float(transform_kwargs.pop("vy_ratio", -0.1))
    vx_ratio: float = float(transform_kwargs.pop("vx_ratio", 0.0))
    flag_do_rot: bool = bool(transform_kwargs.pop("flag_do_rot", True))
    padding_mode: str = str(transform_kwargs.pop("padding_mode", "zeros"))

    # Forward interpolation mode to Kornia warp_affine
    interp_arg = transform_kwargs.pop("interpolation", None)
    if interp_arg == v2.InterpolationMode.NEAREST or (
        isinstance(interp_arg, str) and interp_arg.lower() == "nearest"
    ):
        kgm_mode = "nearest"
    elif interp_arg == v2.InterpolationMode.BICUBIC or (
        isinstance(interp_arg, str) and interp_arg.lower() == "bicubic"
    ):
        kgm_mode = "bicubic"
    else:
        kgm_mode = "bilinear"

    # Pad image if necessary to prevent out-of-bounds indexing (skip for border mode
    # so Kornia replicates real edge pixels instead of adding artificial black borders)
    if padding_mode != "border":
        img = pad_image_by_size(img, dsize)

    # Estimate similarity transform matrix
    M_o2c, M_c2o = _estimate_similar_transform_from_pts(
        pts,
        dsize=dsize,
        scale=scale,
        vx_ratio=vx_ratio,
        vy_ratio=vy_ratio,
        flag_do_rot=flag_do_rot,
        **transform_kwargs,
    )

    # GPU-accelerated affine warp via Kornia — slice only the source ROI before casting to float32
    roi_info = compute_forward_warp_roi(
        M_o2c, int(img.shape[1]), int(img.shape[2]), dsize, dsize, pad=4
    )
    if roi_info is not None:
        rx1, ry1, rx2, ry2, M_roi = roi_info
        warped_img = transform_img_kgm(
            img[:, ry1:ry2, rx1:rx2].float(),
            M_roi,
            dsize=dsize,
            mode=kgm_mode,
            padding_mode=padding_mode,
        )
    else:
        warped_img = transform_img_kgm(
            img.float(), M_o2c, dsize=dsize, mode=kgm_mode, padding_mode=padding_mode
        )

    return _cast_warped_to_dtype(warped_img, img.dtype), M_o2c, M_c2o


@torch.no_grad()
def create_faded_inner_mask(
    size: tuple[int, int],
    border_thickness: int,
    fade_thickness: int,
    blur_radius: int = 3,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Create a mask with a thick black border and a faded white center towards the border.
    The white edges are smoothed using Gaussian blur.

    OPTIMIZED: Thread-safe bounded LRU caching prevents unbounded VRAM retention.
    Parameters:
    - size: Tuple (height, width) for the mask size.
    - border_thickness: The thickness of the outer black border.
    - fade_thickness: The thickness over which the white center fades into the black border.
    - blur_radius: The radius for the Gaussian blur to smooth the white edges.
    - device: Device to perform the computation ('cuda' for GPU, 'cpu' for CPU).

    Returns:
    - mask: A PyTorch tensor containing the mask.
    """
    cache_key = (
        int(size[0]),
        int(size[1]),
        int(border_thickness),
        int(fade_thickness),
        int(blur_radius),
        str(device),
    )

    with _faded_mask_lock:
        if cache_key in _faded_mask_cache:
            _faded_mask_cache.move_to_end(cache_key)
            cached_entry = _faded_mask_cache[cache_key]
        else:
            cached_entry = None
    if cached_entry is not None:
        return _cache_wait_and_record(cached_entry)

    height, width = size
    mask = torch.zeros(
        (height, width), dtype=torch.float32, device=device
    )  # Start with a black mask

    # Define the inner region
    inner_start = border_thickness
    inner_end_x = width - border_thickness
    inner_end_y = height - border_thickness

    # Create grid for distance calculations on the specified device
    y_indices, x_indices = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )

    # Calculate distances to the nearest border for each point
    dist_to_left = x_indices - inner_start
    dist_to_right = inner_end_x - x_indices - 1
    dist_to_top = y_indices - inner_start
    dist_to_bottom = inner_end_y - y_indices - 1

    # Calculate minimum distance to any border
    dist_to_border = torch.minimum(
        torch.minimum(dist_to_left, dist_to_right),
        torch.minimum(dist_to_top, dist_to_bottom),
    )

    # Mask inside the fading region
    fade_region = (dist_to_border >= 0) & (dist_to_border < fade_thickness)
    mask[fade_region] = dist_to_border[fade_region] / fade_thickness

    # Mask in the full white region
    white_region = dist_to_border >= fade_thickness
    mask[white_region] = 1.0

    # Apply Gaussian blur to smooth the white edges
    mask = mask[None, None, :, :]  # Aggiungi batch e channel
    mask = torchvision.transforms.functional.gaussian_blur(
        mask, kernel_size=(blur_radius, blur_radius), sigma=(blur_radius / 2)
    )
    mask = mask[0, 0, :, :].contiguous()

    entry = _cache_record_ready(mask)
    with _faded_mask_lock:
        if cache_key not in _faded_mask_cache:
            if len(_faded_mask_cache) >= _FADED_MASK_CACHE_MAX:
                _faded_mask_cache.popitem(last=False)
            _faded_mask_cache[cache_key] = entry
        else:
            _faded_mask_cache.move_to_end(cache_key)

    return mask


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
@torch.no_grad()
def prepare_paste_back(
    mask_crop, crop_M_c2o, dsize, interpolation=v2.InterpolationMode.BILINEAR
):
    """
    OPTIMIZED: prepare mask for later image paste back using direct GPU warping (Kornia).
    """
    # pad image by image size
    mask_crop = pad_image_by_size(mask_crop, (dsize[0], dsize[1]))

    # Use Kornia to warp the mask back to original space in one GPU pass
    mask_ori = transform_img_kgm(mask_crop.float(), crop_M_c2o, dsize=dsize)

    return mask_ori


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/crop.py
@torch.no_grad()
def paste_back(
    img_crop, M_c2o, img_ori, mask_ori, interpolation=v2.InterpolationMode.BILINEAR
):
    """
    OPTIMIZED: paste back the image using Kornia for Affine Transform
    and PyTorch in-place operations for blending to save VRAM and latency.
    """
    dsize = (img_ori.shape[1], img_ori.shape[2])

    # pad image by image size
    img_crop = pad_image_by_size(img_crop, dsize)

    # Transform the crop back to the original image space using Kornia
    output = transform_img_kgm(img_crop.float(), M_c2o, dsize=dsize)

    # F-03: clone before in-place ops to avoid mutating the caller's tensor
    img_ori_float = img_ori.clone().float()

    # Highly optimized in-place blending to avoid memory fragmentation
    # output = mask_ori * output + (1 - mask_ori) * img_ori
    output.mul_(mask_ori)
    output.add_(img_ori_float.mul_(1.0 - mask_ori))

    # Clamp and convert back to uint8
    output.clamp_(0, 255)

    return output.to(torch.uint8)


@torch.no_grad()
def paste_back_adv(
    img_crop: torch.Tensor,
    M_c2o: np.ndarray,
    img: torch.Tensor,
    mask_crop: torch.Tensor,
    interpolation=None,
    input_range: str = "auto",
    crop_range: str | None = None,
    img_range: str | None = None,
) -> torch.Tensor:
    """
    Paste back the transformed cropped image onto the original image with a mask.
    OPTIMIZED: Eliminates full-frame padding. Calculates the bounding box of the
    transformed face, warps locally via Kornia, and blends in-place.
    Saves massive VRAM and compute time on high-resolution (HD/4K) footage.
    """
    if M_c2o is None or not np.all(np.isfinite(M_c2o)):
        return img

    # 1. Calculate the bounding box of the transformed crop in the original image space
    crop_h, crop_w = img_crop.shape[1], img_crop.shape[2]
    corners = np.array(
        [[0, 0], [0, crop_h - 1], [crop_w - 1, 0], [crop_w - 1, crop_h - 1]],
        dtype=np.float32,
    )

    x = M_c2o[0, 0] * corners[:, 0] + M_c2o[0, 1] * corners[:, 1] + M_c2o[0, 2]
    y = M_c2o[1, 0] * corners[:, 0] + M_c2o[1, 1] * corners[:, 1] + M_c2o[1, 2]

    # Constrain the bounding box to the actual dimensions of the original image
    left = max(math.floor(np.min(x)) - 1, 0)
    top = max(math.floor(np.min(y)) - 1, 0)
    right = min(math.ceil(np.max(x)) + 2, img.shape[2])
    bottom = min(math.ceil(np.max(y)) + 2, img.shape[1])

    bw = right - left
    bh = bottom - top

    # Failsafe: if the bounding box is completely off-screen or degenerate (< 2px for align_corners), return original
    if bw < 2 or bh < 2:
        return img

    # 2. Adjust transformation matrix for the localized bounding box
    M_local = M_c2o.copy()
    M_local[0, 2] -= left
    M_local[1, 2] -= top

    # 3. Ensure input crops are float32 [0, 1] for precise Kornia warping
    _crop_range = input_range if crop_range is None else crop_range
    _img_range = input_range if img_range is None else img_range
    if img_crop.dtype == torch.uint8:
        img_crop_f = img_crop.float() / 255.0
    elif _crop_range == "0_255":
        img_crop_f = img_crop.float() / 255.0
    elif _crop_range == "0_1":
        img_crop_f = img_crop.float()
    else:
        img_crop_f = img_crop.float()
        if img_crop_f.numel() > 0 and img_crop_f.max() > 1.0:
            img_crop_f = img_crop_f / 255.0

    if mask_crop.dtype == torch.uint8:
        mask_crop_f = mask_crop.float() / 255.0
    else:
        mask_crop_f = mask_crop.float()
        if mask_crop_f.numel() > 0 and mask_crop_f.max() > 1.0:
            mask_crop_f = mask_crop_f / 255.0

    if interpolation == v2.InterpolationMode.NEAREST or (
        isinstance(interpolation, str) and interpolation.lower() == "nearest"
    ):
        _warp_mode = "nearest"
    elif interpolation == v2.InterpolationMode.BICUBIC or (
        isinstance(interpolation, str) and interpolation.lower() == "bicubic"
    ):
        _warp_mode = "bicubic"
    else:
        _warp_mode = "bilinear"

    # 4. Warp img_crop and mask_crop LOCALLY via warp_affine_fast (packed 4ch single warp for bilinear)
    if (
        _warp_mode == "bilinear"
        and img_crop_f.ndim == 3
        and mask_crop_f.ndim in (2, 3)
        and img_crop_f.shape[-2:] == mask_crop_f.shape[-2:]
    ):
        mask_was_2d = mask_crop_f.ndim == 2
        mask_3d = mask_crop_f.unsqueeze(0) if mask_was_2d else mask_crop_f
        c_img = int(img_crop_f.shape[0])
        packed = torch.cat([img_crop_f, mask_3d], dim=0).unsqueeze(0)
        warped_packed = warp_affine_fast(
            packed,
            M_local,
            dsize=(bh, bw),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)
        img_warped = warped_packed[:c_img].clamp_(0.0, 1.0)
        mask_warped = warped_packed[c_img:].clamp_(0.0, 1.0)
        if mask_was_2d:
            mask_warped = mask_warped.squeeze(0)
    else:
        img_warped = (
            warp_affine_fast(
                img_crop_f.unsqueeze(0),
                M_local,
                dsize=(bh, bw),
                mode=_warp_mode,
                padding_mode="zeros",
                align_corners=True,
            )
            .squeeze(0)
            .clamp_(0.0, 1.0)
        )
        mask_in = (
            mask_crop_f.unsqueeze(0)
            if mask_crop_f.ndim == 3
            else mask_crop_f.unsqueeze(0).unsqueeze(0)
        )
        mask_warped = (
            warp_affine_fast(
                mask_in,
                M_local,
                dsize=(bh, bw),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            .squeeze(0)
            .clamp_(0.0, 1.0)
        )
        if mask_crop_f.ndim == 2:
            mask_warped = mask_warped.squeeze(0)

    # 5. Extract ONLY the localized ROI before float32 cast, blend, and write back
    if img.is_inference():
        img = img.clone()

    img_is_uint8 = img.dtype == torch.uint8
    raw_roi = img[:, top:bottom, left:right]
    if img_is_uint8:
        target_roi = raw_roi.float() / 255.0
        img_is_255_float = False
    elif _img_range == "0_255":
        img_is_255_float = True
        target_roi = raw_roi.float() / 255.0
    elif _img_range == "0_1":
        img_is_255_float = False
        target_roi = raw_roi.float()
    else:
        raw_roi_f = raw_roi.float()
        roi_max = raw_roi_f.max() if raw_roi_f.numel() > 0 else 0.0
        img_is_255_float = bool(
            roi_max > 1.0 or (roi_max == 0.0 and img.numel() > 0 and img.max() > 1.0)
        )
        target_roi = raw_roi_f / 255.0 if img_is_255_float else raw_roi_f

    # In-place blending logic
    blended_roi = (img_warped * mask_warped) + (target_roi * (1.0 - mask_warped))

    # Cast back to the original image tensor
    if img_is_uint8:
        img[:, top:bottom, left:right] = torch.clamp(blended_roi * 255.0, 0, 255).to(
            torch.uint8
        )
    elif img_is_255_float:
        img[:, top:bottom, left:right] = torch.clamp(
            blended_roi * 255.0, 0.0, 255.0
        ).to(img.dtype)
    else:
        img[:, top:bottom, left:right] = torch.clamp(blended_roi, 0.0, 1.0).to(
            img.dtype
        )

    return img


@torch.no_grad()
def paste_back_kgm(img_crop, M_c2o, img_ori, mask_ori):
    """paste back the image"""
    dsize = (img_ori.shape[1], img_ori.shape[2])

    # pad image by image size
    img_crop = pad_image_by_size(img_crop, (img_ori.shape[1], img_ori.shape[2]))

    img_crop = img_crop.float()
    img_back = transform_img_kgm(img_crop, M_c2o, dsize=dsize)
    img_back = torch.clip(mask_ori * img_back + (1 - mask_ori) * img_ori, 0, 255)

    return img_back.to(torch.uint8)


@torch.no_grad()
def transform_img_kgm(
    img,
    M,
    dsize,
    mode="bilinear",
    padding_mode="zeros",
    align_corners=True,
    fill_value=(0, 0, 0),
):
    """Conduct similarity or affine transformation to the image using PyTorch CUDA.

    Args:
    img (torch.Tensor): Input image tensor (C x H x W)
    M (torch.Tensor): 2x3 or 3x3 transformation matrix
    dsize (tuple[int, int]): size of the output image (height, width).
    mode(str, optional): interpolation mode to calculate output values 'bilinear' | 'nearest'. Default: "bilinear"
    align_corners (bool, optional): mode for grid_generation. Default: True
    fill_value (Tensor, optional): tensor of shape that fills the padding area. Only supported for RGB. Default: zeros(3)

    Returns:
    torch.Tensor: Transformed image
    """
    if isinstance(dsize, tuple) or isinstance(dsize, list):
        _dsize = tuple(dsize)
    else:
        _dsize = (dsize, dsize)

    if padding_mode != "fill" and align_corners:
        return warp_affine_fast(
            img,
            M,
            dsize=(_dsize[0], _dsize[1]),
            mode=mode,
            padding_mode=padding_mode,
            align_corners=True,
        )

    # Convert M to a torch tensor if it is a numpy.ndarray
    if isinstance(M, np.ndarray):
        M = torch.from_numpy(M).to(img.device, dtype=img.dtype)

        # Prepare the transformation matrix
    M = M[:2, :]  # Ensure it's a 2x3 matrix

    img_transformed = kgm.warp_affine(
        src=img.unsqueeze(0),
        M=M[None],
        dsize=(_dsize[0], _dsize[1]),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
        fill_value=fill_value,
    )
    img_transformed = img_transformed.squeeze(0)

    return img_transformed


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
def calculate_distance_ratio(
    lmk: np.ndarray, idx1: int, idx2: int, idx3: int, idx4: int, eps: float = 1e-6
) -> np.ndarray:
    return np.linalg.norm(lmk[:, idx1] - lmk[:, idx2], axis=1, keepdims=True) / (
        np.linalg.norm(lmk[:, idx3] - lmk[:, idx4], axis=1, keepdims=True) + eps
    )


def calc_eye_close_ratio(
    lmk: np.ndarray, target_eye_ratio: np.ndarray = None
) -> np.ndarray:
    """
    Calculates the Eye Aspect Ratio (EAR) with strict projection safeguards.
    Includes Profile Occlusion Detection and Symmetric Blink Harmonization
    to completely eliminate "fisheyes" and "lazy eyes".

    Args:
        lmk: Array of shape (N, 203, 2) or (1, 203, 2) containing landmarks.
        target_eye_ratio: Optional target ratio to concatenate.

    Returns:
        np.ndarray: The safely clamped and harmonized eye ratios.
    """
    # 1. Calculate raw horizontal width of the eyes
    raw_left_width = np.linalg.norm(lmk[:, 0] - lmk[:, 12], axis=1, keepdims=True)
    raw_right_width = np.linalg.norm(lmk[:, 24] - lmk[:, 36], axis=1, keepdims=True)

    # SAFEGUARD A: Profile Occlusion Detection (The Fisheye Fix)
    # If one eye is significantly narrower horizontally than the other (< 55%),
    # the face is turned. The hidden eye's 2D landmarks are unreliable.
    left_occluded = raw_left_width < (raw_right_width * 0.55)
    right_occluded = raw_right_width < (raw_left_width * 0.55)

    # SAFEGUARD B: Clamp minimum width to prevent ZeroDivision on extreme squishing
    min_eye_width = 4.0
    left_eye_width = np.maximum(raw_left_width, min_eye_width)
    right_eye_width = np.maximum(raw_right_width, min_eye_width)

    # 2. Calculate vertical height of the eyes
    left_eye_height = np.linalg.norm(lmk[:, 6] - lmk[:, 18], axis=1, keepdims=True)
    right_eye_height = np.linalg.norm(lmk[:, 30] - lmk[:, 42], axis=1, keepdims=True)

    # 3. Calculate Base Ratios
    lefteye_close_ratio = left_eye_height / left_eye_width
    righteye_close_ratio = right_eye_height / right_eye_width

    # SAFEGUARD C: Apply Occlusion Lock
    # Force the hidden eye to perfectly mirror the visible eye's EAR.
    # This prevents the network from rendering a bulging wide-open eye.
    lefteye_close_ratio = np.where(
        left_occluded, righteye_close_ratio, lefteye_close_ratio
    )
    righteye_close_ratio = np.where(
        right_occluded, lefteye_close_ratio, righteye_close_ratio
    )

    # SAFEGUARD D: Symmetric Blink Harmonization (Anti "Lazy-Eye")
    blink_threshold = 0.28
    is_blinking = (lefteye_close_ratio < blink_threshold) & (
        righteye_close_ratio < blink_threshold
    )

    avg_ratio = (lefteye_close_ratio + righteye_close_ratio) / 2.0

    lefteye_close_ratio = np.where(is_blinking, avg_ratio, lefteye_close_ratio)
    righteye_close_ratio = np.where(is_blinking, avg_ratio, righteye_close_ratio)

    # SAFEGUARD E: Hard clamp the final ratio to biologically plausible limits.
    max_safe_ear = 0.45
    lefteye_close_ratio = np.clip(lefteye_close_ratio, 0.0, max_safe_ear)
    righteye_close_ratio = np.clip(righteye_close_ratio, 0.0, max_safe_ear)

    if target_eye_ratio is not None:
        return np.concatenate(
            [lefteye_close_ratio, righteye_close_ratio, target_eye_ratio], axis=1
        )
    else:
        return np.concatenate([lefteye_close_ratio, righteye_close_ratio], axis=1)


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
# def calc_lip_close_ratio(lmk: np.ndarray) -> np.ndarray:
#    return calculate_distance_ratio(lmk, 90, 102, 48, 66)
def calc_lip_close_ratio(lmk: np.ndarray) -> np.ndarray:
    """
    Calculates the Mouth Aspect Ratio (MAR) with strict projection safeguards.
    Prevents division by zero on profile faces or extreme pouting,
    which causes the lower face to collapse or the mouth to stretch unnaturally.

    Args:
        lmk: Array of shape (N, 203, 2) or (1, 203, 2) containing landmarks.

    Returns:
        np.ndarray: The clamped lip ratios to safely feed the retargeting network.
    """
    # 1. Calculate horizontal width of the mouth (Denominator)
    # Indices based on 203-point format: Left mouth corner (48), Right mouth corner (66)
    mouth_width = np.linalg.norm(lmk[:, 48] - lmk[:, 66], axis=1, keepdims=True)

    # SAFEGUARD A: Clamp minimum width to prevent MAR explosion.
    # A mouth width below 8.0 pixels implies extreme profile, heavy occlusion, or severe pout.
    min_mouth_width = 8.0
    mouth_width = np.maximum(mouth_width, min_mouth_width)

    # 2. Calculate vertical height of the lips (Numerator)
    # Indices: Upper lip center (90), Lower lip center (102)
    lip_height = np.linalg.norm(lmk[:, 90] - lmk[:, 102], axis=1, keepdims=True)

    # 3. Calculate Base Ratio
    mar = lip_height / mouth_width

    # SAFEGUARD B: Hard clamp the final ratio to biologically plausible limits (0.0 to 0.85).
    # Normal human mouth aspect ratio rarely exceeds 0.75 even when shouting or yawning.
    max_safe_mar = 0.85
    mar = np.clip(mar, 0.0, max_safe_mar)

    return mar


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/camera.py
def headpose_pred_to_degree(pred):
    """
    Converts a headpose prediction to degrees.

    Args:
        pred: (bs, 66) or (bs, 1) or other shapes.
              (bs, 66) indicates a classification task with 66 classes.

    Returns:
        degree: Converted headpose prediction in degrees if input shape is (bs, 66).
                Otherwise, returns the input as is.
    """
    # Check if pred is (bs, 66)
    if pred.ndim > 1 and pred.shape[1] == 66:
        # Get the device of the input tensor
        device = pred.device

        # Create an index tensor [0, 1, 2, ..., 65]
        idx_tensor = [idx for idx in range(0, 66)]
        idx_tensor = torch.FloatTensor(idx_tensor).to(device)

        # Apply softmax to get probabilities over the 66 classes
        pred = torch.nn.functional.softmax(pred, dim=1)

        # Calculate the weighted sum (degree estimation)
        # This step computes the sum of probabilities * indices and scales the result
        degree = torch.sum(pred * idx_tensor, axis=1) * 3 - 97.5

        return degree

    # If input is not (bs, 66), return it unchanged
    return pred


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/camera.py
def get_rotation_matrix(pitch_, yaw_, roll_) -> torch.Tensor:
    """
    Calculates the 3D rotation matrix from Euler angles (in degrees).
    OPTIMIZED: Direct device allocation eliminates CPU-to-GPU PCIe transfer overhead.
    """

    # Helper to securely cast to tensor on the right device if needed
    def _to_tensor(val):
        if isinstance(val, torch.Tensor):
            return val
        return torch.tensor(val, dtype=torch.float32)

    pitch = _to_tensor(pitch_)
    yaw = _to_tensor(yaw_)
    roll = _to_tensor(roll_)

    # Convert degrees to radians
    pitch = pitch / 180.0 * torch.pi
    yaw = yaw / 180.0 * torch.pi
    roll = roll / 180.0 * torch.pi

    device = pitch.device
    dtype = pitch.dtype

    # Ensure 2D shape (bs, 1)
    if pitch.ndim == 1:
        pitch = pitch.unsqueeze(1)
    if yaw.ndim == 1:
        yaw = yaw.unsqueeze(1)
    if roll.ndim == 1:
        roll = roll.unsqueeze(1)

    bs = pitch.shape[0]

    # FIXED: Allocate directly on VRAM. No .to(device) chaining.
    ones = torch.ones([bs, 1], device=device, dtype=dtype)
    zeros = torch.zeros([bs, 1], device=device, dtype=dtype)

    # Rotation matrix around x-axis (pitch)
    rot_x = torch.cat(
        [
            ones,
            zeros,
            zeros,
            zeros,
            torch.cos(pitch),
            -torch.sin(pitch),
            zeros,
            torch.sin(pitch),
            torch.cos(pitch),
        ],
        dim=1,
    ).reshape([bs, 3, 3])

    # Rotation matrix around y-axis (yaw)
    rot_y = torch.cat(
        [
            torch.cos(yaw),
            zeros,
            torch.sin(yaw),
            zeros,
            ones,
            zeros,
            -torch.sin(yaw),
            zeros,
            torch.cos(yaw),
        ],
        dim=1,
    ).reshape([bs, 3, 3])

    # Rotation matrix around z-axis (roll)
    rot_z = torch.cat(
        [
            torch.cos(roll),
            -torch.sin(roll),
            zeros,
            torch.sin(roll),
            torch.cos(roll),
            zeros,
            zeros,
            zeros,
            ones,
        ],
        dim=1,
    ).reshape([bs, 3, 3])

    # Combine the rotations (z, y, x)
    rot = rot_z @ rot_y @ rot_x

    # Return the transposed rotation matrix
    return rot.permute(0, 2, 1)


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
def transform_keypoint(kp_info: dict):
    """
    Transforms the keypoints using the pose (pitch, yaw, roll), shift (translation), and expression deformation.

    Args:
        kp_info: A dictionary containing the following keys:
            - 'kp': Tensor of shape (bs, k, 3), the keypoints.
            - 'pitch', 'yaw', 'roll': Tensors representing head pose angles.
            - 't': Translation vector (bs, 3).
            - 'exp': Expression deformation vector (bs, k, 3).
            - 'scale': Scaling factor.

    Returns:
        kp_transformed: Transformed keypoints of shape (bs, k, 3).
    """
    kp = kp_info["kp"]  # (bs, k, 3) keypoints
    pitch, yaw, roll = kp_info["pitch"], kp_info["yaw"], kp_info["roll"]
    t, exp = kp_info["t"], kp_info["exp"]
    scale = kp_info["scale"]

    # Convert pose angles to degrees
    pitch = headpose_pred_to_degree(pitch)
    yaw = headpose_pred_to_degree(yaw)
    roll = headpose_pred_to_degree(roll)

    # Determine the batch size
    bs = kp.shape[0]

    # Determine the number of keypoints
    if kp.ndim == 2:
        num_kp = kp.shape[1] // 3  # For shape (bs, num_kpx3)
    else:
        num_kp = kp.shape[1]  # For shape (bs, num_kp, 3)

    # Get the rotation matrix based on pitch, yaw, and roll
    rot_mat = get_rotation_matrix(pitch, yaw, roll)  # (bs, 3, 3)

    # Apply the transformation: s * (R * x_c,s + exp) + t
    kp_transformed = kp.view(bs, num_kp, 3) @ rot_mat + exp.view(bs, num_kp, 3)
    kp_transformed *= scale[..., None]  # Apply scaling

    # Apply translation, only to x and y (ignore z)
    kp_transformed[:, :, 0:2] += t[:, None, 0:2]

    return kp_transformed


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_eyeball_direction(
    eyeball_direction_x, eyeball_direction_y, delta_new, **kwargs
):
    if eyeball_direction_x > 0:
        delta_new[0, 11, 0] += eyeball_direction_x * 0.0007
        delta_new[0, 15, 0] += eyeball_direction_x * 0.001
    else:
        delta_new[0, 11, 0] += eyeball_direction_x * 0.001
        delta_new[0, 15, 0] += eyeball_direction_x * 0.0007

    delta_new[0, 11, 1] += eyeball_direction_y * -0.0005
    delta_new[0, 15, 1] += eyeball_direction_y * -0.0006
    blink = -eyeball_direction_y / 2.0

    delta_new[0, 11, 1] += blink * -0.0005
    delta_new[0, 13, 1] += blink * 0.0004
    delta_new[0, 15, 1] += blink * -0.0006
    delta_new[0, 16, 1] += blink * 0.00025

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_smile(smile, delta_new, **kwargs):
    delta_new[0, 20, 1] += smile * -0.01
    delta_new[0, 14, 1] += smile * -0.02
    delta_new[0, 17, 1] += smile * 0.0065
    delta_new[0, 17, 2] += smile * 0.003
    delta_new[0, 13, 1] += smile * -0.00275
    delta_new[0, 16, 1] += smile * -0.00275
    delta_new[0, 3, 1] += smile * -0.0035
    delta_new[0, 7, 1] += smile * -0.0035

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_wink(wink, delta_new, **kwargs):
    delta_new[0, 11, 1] += wink * 0.001
    delta_new[0, 13, 1] += wink * -0.0003
    delta_new[0, 17, 0] += wink * 0.0003
    delta_new[0, 17, 1] += wink * 0.0003
    delta_new[0, 3, 1] += wink * -0.0003

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_eyebrow(eyebrow, delta_new, **kwargs):
    if eyebrow > 0:
        delta_new[0, 1, 1] += eyebrow * 0.001
        delta_new[0, 2, 1] += eyebrow * -0.001
    else:
        delta_new[0, 1, 0] += eyebrow * -0.001
        delta_new[0, 2, 0] += eyebrow * 0.001
        delta_new[0, 1, 1] += eyebrow * 0.0003
        delta_new[0, 2, 1] += eyebrow * -0.0003

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_lip_variation_zero(lip_variation_zero, delta_new, **kwargs):
    delta_new[0, 19, 0] += lip_variation_zero

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_lip_variation_one(lip_variation_one, delta_new, **kwargs):
    delta_new[0, 14, 1] += lip_variation_one * 0.001
    delta_new[0, 3, 1] += lip_variation_one * -0.0005
    delta_new[0, 7, 1] += lip_variation_one * -0.0005
    delta_new[0, 17, 2] += lip_variation_one * -0.0005

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_lip_variation_two(lip_variation_two, delta_new, **kwargs):
    delta_new[0, 20, 2] += lip_variation_two * -0.001
    delta_new[0, 20, 1] += lip_variation_two * -0.001
    delta_new[0, 14, 1] += lip_variation_two * -0.001

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_lip_variation_three(lip_variation_three, delta_new, **kwargs):
    delta_new[0, 19, 1] += lip_variation_three * 0.001
    delta_new[0, 19, 2] += lip_variation_three * 0.0001
    delta_new[0, 17, 1] += lip_variation_three * -0.0001

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_mov_x(mov_x, delta_new, **kwargs):
    delta_new[0, 5, 0] += mov_x

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/gradio_pipeline.py
@torch.no_grad()
def update_delta_new_mov_y(mov_y, delta_new, **kwargs):
    delta_new[0, 5, 1] += mov_y

    return delta_new


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
def calc_combined_eye_ratio(c_d_eyes_i, source_lmk, device="cuda"):
    """
    FIX: Averages the driving eye ratios to prevent left-eye dominance bias.
    Ensures symmetric baseline retargeting for the LivePortrait generator.
    """
    c_s_eyes = calc_eye_close_ratio(source_lmk[None])
    c_s_eyes_tensor = torch.from_numpy(c_s_eyes).float().to(device)

    # Safely extract left and right eye ratios
    left_eye_ratio = c_d_eyes_i[0][0]
    right_eye_ratio = c_d_eyes_i[0][1] if len(c_d_eyes_i[0]) > 1 else left_eye_ratio

    # Calculate the mean to harmonize the retargeting delta
    mean_eye_ratio = (left_eye_ratio + right_eye_ratio) / 2.0

    c_d_eyes_i_numpy_m = np.array([mean_eye_ratio], dtype=np.float32)

    # Minimum 0.08 clamp to prevent eyelid mesh overlapping (Z-fighting)
    c_d_eyes_i_numpy = np.array([max(c_d_eyes_i_numpy_m[0], 0.08)], dtype=np.float32)
    c_d_eyes_i_tensor = torch.from_numpy(c_d_eyes_i_numpy).reshape(1, 1).to(device)

    # Format: [c_s,eyes, c_d,eyes,i]
    combined_eye_ratio_tensor = torch.cat([c_s_eyes_tensor, c_d_eyes_i_tensor], dim=1)

    return combined_eye_ratio_tensor


def calc_independent_eye_ratios(
    c_d_eyes_i: np.ndarray, source_lmk: np.ndarray, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates separate retargeting tensors for Left and Right eyes.
    Enables the 'Split-Eye' asymmetric blink (winking) trick.
    """
    c_s_eyes = calc_eye_close_ratio(source_lmk[None])
    c_s_eyes_tensor = torch.from_numpy(c_s_eyes).float().to(device)

    # Safely extract left and right eye ratios
    left_eye_ratio = float(c_d_eyes_i[0][0])
    right_eye_ratio = (
        float(c_d_eyes_i[0][1]) if len(c_d_eyes_i[0]) > 1 else left_eye_ratio
    )

    # Clamp to 0.08 minimum to avoid 3D mesh overlap (Z-fighting on eyelids)
    left_val = np.array([max(left_eye_ratio, 0.08)], dtype=np.float32)
    right_val = np.array([max(right_eye_ratio, 0.08)], dtype=np.float32)

    left_tensor = torch.from_numpy(left_val).reshape(1, 1).to(device)
    right_tensor = torch.from_numpy(right_val).reshape(1, 1).to(device)

    # Format: [c_s_left, c_s_right, target_specific_eye]
    ratio_left_target = torch.cat([c_s_eyes_tensor, left_tensor], dim=1)
    ratio_right_target = torch.cat([c_s_eyes_tensor, right_tensor], dim=1)

    return ratio_left_target, ratio_right_target


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/live_portrait_wrapper.py
def calc_combined_lip_ratio(c_d_lip_i, source_lmk, device="cuda"):
    c_s_lip = calc_lip_close_ratio(source_lmk[None])
    c_s_lip_tensor = torch.from_numpy(c_s_lip).float().to(device)
    # c_d_lip_i_tensor = torch.Tensor([c_d_lip_i[0]]).to(device).reshape(1, 1) # 1x1
    c_d_lip_i_numpy = np.array(
        [c_d_lip_i[0]], dtype=np.float32
    )  # Assicurati che sia un array NumPy
    c_d_lip_i_tensor = torch.from_numpy(c_d_lip_i_numpy).to(device).reshape(1, 1)  # 1x1
    # [c_s,lip, c_d,lip,i]
    combined_lip_ratio_tensor = torch.cat(
        [c_s_lip_tensor, c_d_lip_i_tensor], dim=1
    )  # 1x2

    return combined_lip_ratio_tensor


# imported from https://github.com/KwaiVGI/LivePortrait/blob/main/src/utils/helper.py
def concat_feat(kp_source: torch.Tensor, kp_driving: torch.Tensor) -> torch.Tensor:
    """
    kp_source: (bs, k, 3)
    kp_driving: (bs, k, 3)
    Return: (bs, 2k*3)
    """
    bs_src = kp_source.shape[0]
    bs_dri = kp_driving.shape[0]
    assert bs_src == bs_dri, "batch size must be equal"

    feat = torch.cat([kp_source.view(bs_src, -1), kp_driving.view(bs_dri, -1)], dim=1)
    return feat


def apply_laplace_filter(img: torch.Tensor) -> torch.Tensor:
    """
    Applies a Laplacian edge-detection filter to a grayscale image tensor.
    OPTIMIZED: Caches the Laplace tensor strictly per-device to prevent allocating
    a new 3x3 matrix in VRAM on every single frame.
    """
    device_str = str(img.device)

    with _laplace_kernel_lock:
        cached_entry = _laplace_kernel_cache.get(device_str)
        if cached_entry is None:
            laplace_kernel = (
                torch.tensor(
                    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                    dtype=torch.float32,
                    device=img.device,
                )
                .unsqueeze(0)
                .unsqueeze(0)
            )
            _laplace_kernel_cache[device_str] = _cache_record_ready(laplace_kernel)
        else:
            laplace_kernel = None
    if cached_entry is not None:
        laplace_kernel = _cache_wait_and_record(cached_entry)

    # Erweitere den Graustufen-Bild-Tensor für Faltung (Batches und Kanäle hinzufügen)
    img_expanded = img.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W) für die Faltung

    # Faltung mit dem Laplace-Kernel durchführen
    laplacian = torch.nn.functional.conv2d(img_expanded, laplace_kernel, padding=1)

    return laplacian.squeeze(0).squeeze(0)  # (H, W)


def _map_jpeg_quality(
    base_q: int,
    face_scale: float,
    *,
    gamma: float = 0.6,
    strength: float = 1.0,
    q_min: int = 5,
    q_max: int = 95,
) -> int:
    """
    base_q:  UI-Wert [1..100]
    face_scale: tform.scale = (Original-Gesichtsbreite)/512
                <1 -> Gesicht war kleiner (upsampled); >1 -> größer (downsampled)
    gamma:    Krümmung (0.4..0.8 fühlt sich gut an)
    strength: 0..1, wie stark die Skalierung vom base_q abweicht
    q_min/q_max: harte Klammern (vermeidet Extremwerte)
    """
    # numerisch stabil klammern
    f = max(0.25, min(4.0, float(face_scale)))  # weicher Arbeitsbereich
    # norm >1, wenn f<1; norm <1, wenn f>1
    norm = (1.0 / f) ** gamma

    # weiche Mischung: bei strength=0 → base_q, bei 1 → volle Skalierung
    q_scaled = base_q * norm
    q_eff = (1.0 - strength) * base_q + strength * q_scaled

    # sauber runden + clampen
    q_eff = int(round(max(q_min, min(q_max, q_eff))))
    return q_eff


@torch.no_grad()
def jpegBlur(img: torch.Tensor, q: int) -> torch.Tensor:
    """
    img: [3,H,W], float32 (0..255) ODER (0..1) ODER uint8 (0..255)
    q:   1..100
    """
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError("Image must have shape [3,H,W].")
    device = img.device

    # in uint8 konvertieren (sauber klammern + runden)
    if img.dtype == torch.float32 or img.dtype == torch.float64:
        # Erkennen, ob 0..1 -> auf 0..255 hochskalieren
        mx = float(img.max().detach().item())
        if mx <= 1.0 + 1e-6:
            img_uint8 = (img.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu()
        else:
            img_uint8 = img.clamp(0, 255).round().to(torch.uint8).cpu()
    elif img.dtype == torch.uint8:
        img_uint8 = img.cpu()
    else:
        img_uint8 = img.to(torch.float32).clamp(0, 255).round().to(torch.uint8).cpu()

    # Encoding erwartet [H,W,C] auf CPU
    img_hwc = img_uint8.contiguous()  # .permute(1, 2, 0).contiguous()
    buf = torchvision.io.encode_jpeg(img_hwc, quality=int(q))
    out_hwc = torchvision.io.decode_jpeg(buf)  # [H,W,C], uint8
    out_chw = out_hwc  # .permute(2, 0, 1).contiguous()       # [3,H,W]

    return out_chw.to(device=device, dtype=torch.float32)


@torch.no_grad()
def histogram_matching(
    source_image: torch.Tensor, target_image: torch.Tensor, diffslider: float
) -> torch.Tensor:
    """
    Exact Histogram Matching using a zero-sync vectorized 3-channel GPU LUT.
    Operates in perceptual sRGB space with 1024 bins and linear CDF interpolation
    to avoid shadow posterization and hard dark-pixel cutoffs.
    """
    device = source_image.device
    dtype = target_image.dtype
    NUM_BINS = 1024

    # 1. Normalize [0, 1] in perceptual sRGB space
    s_img = source_image.to(device, dtype=torch.float32) / 255.0
    t_img = target_image.to(device, dtype=torch.float32) / 255.0

    # 2. Exclude only pure black [0, 0, 0] warp padding in sRGB (zero host sync)
    s_pad = s_img.sum(dim=0) > 1e-4
    t_pad = t_img.sum(dim=0) > 1e-4

    s_flat = s_img.reshape(3, -1)
    t_flat = t_img.reshape(3, -1)

    scale = float(NUM_BINS - 1)
    s_bins = (s_flat * scale).round().clamp_(0.0, scale).to(torch.int64)
    t_bins = (t_flat * scale).round().clamp_(0.0, scale).to(torch.int64)

    s_w = s_pad.reshape(1, -1).float().expand(3, -1)
    t_w = t_pad.reshape(1, -1).float().expand(3, -1)

    src_hist = torch.full((3, NUM_BINS), 1e-6, device=device, dtype=torch.float32)
    tgt_hist = torch.full((3, NUM_BINS), 1e-6, device=device, dtype=torch.float32)
    src_hist.scatter_add_(1, s_bins, s_w)
    tgt_hist.scatter_add_(1, t_bins, t_w)

    # Branchless all-black failsafe (adds +1 to bin 0 when mask has 0 valid pixels)
    src_hist[:, 0:1] = src_hist[:, 0:1] + (s_pad.float().sum() == 0).float()
    tgt_hist[:, 0:1] = tgt_hist[:, 0:1] + (t_pad.float().sum() == 0).float()

    src_cdf = torch.cumsum(src_hist, dim=1)
    src_cdf = src_cdf / src_cdf[:, -1:]
    tgt_cdf = torch.cumsum(tgt_hist, dim=1)
    tgt_cdf = tgt_cdf / tgt_cdf[:, -1:]

    # Linearly interpolated inverse-CDF LUT
    hi = torch.searchsorted(src_cdf, tgt_cdf, right=False).clamp_(0, NUM_BINS - 1)
    lo = (hi - 1).clamp_(0, NUM_BINS - 1)
    cdf_hi = torch.gather(src_cdf, 1, hi)
    cdf_lo = torch.gather(src_cdf, 1, lo)
    cdf_diff = cdf_hi - cdf_lo
    frac = torch.where(
        (hi > lo) & (cdf_diff > 1e-12),
        ((tgt_cdf - cdf_lo) / cdf_diff.clamp_min(1e-12)).clamp_(0.0, 1.0),
        torch.zeros_like(tgt_cdf),
    )
    lut = (lo.float() + frac * (hi - lo).float()) / scale  # (3, NUM_BINS)

    # Smoothly interpolate target values through the LUT
    t_pos = (t_flat * scale).clamp_(0.0, scale)
    idx0 = t_pos.floor().to(torch.int64)
    idx1 = (idx0 + 1).clamp_max(NUM_BINS - 1)
    w = t_pos - idx0.float()
    mapped = (
        torch.gather(lut, 1, idx0) * (1.0 - w) + torch.gather(lut, 1, idx1) * w
    ).view_as(t_img)
    matched_target = torch.where(t_pad.unsqueeze(0), mapped, t_img)

    # 3. Blend result in sRGB space based on the diffslider [0, 100]
    alpha = diffslider / 100.0
    final_image = (1.0 - alpha) * t_img + alpha * matched_target

    # 4. Scale back to [0, 255], round for uint8, clamp, and match original dtype
    final_scaled = final_image * 255.0
    if dtype == torch.uint8:
        final_scaled = final_scaled.round()
    final_image_out = torch.clamp(final_scaled, 0.0, 255.0)

    return final_image_out.to(dtype=dtype)


@torch.no_grad()
def histogram_matching_withmask(
    source_image: torch.Tensor,
    target_image: torch.Tensor,
    mask: torch.Tensor,
    diffslider: float,
) -> torch.Tensor:
    """
    Exact Histogram Matching using a zero-sync vectorized 3-channel GPU LUT,
    restricted to a mask in perceptual sRGB space with 1024 bins and linear
    CDF interpolation.
    """
    device = source_image.device
    dtype = target_image.dtype
    NUM_BINS = 1024

    # 1. Format user mask safely
    if mask.is_floating_point():
        base_mask = mask.to(device=device) > 0.05
    else:
        base_mask = mask.to(device=device, dtype=torch.bool)
    if base_mask.dim() == 3 and base_mask.size(0) == 1:
        base_mask = base_mask.squeeze(0)

    # 2. Normalize [0, 1] in perceptual sRGB space
    s_img = source_image.to(device, dtype=torch.float32) / 255.0
    t_img = target_image.to(device, dtype=torch.float32) / 255.0

    # 3. Exclude pure black [0, 0, 0] warp padding from histogram stats only
    s_mask_valid = base_mask & (s_img.sum(dim=0) > 1e-4)
    t_mask_valid = base_mask & (t_img.sum(dim=0) > 1e-4)

    s_flat = s_img.reshape(3, -1)
    t_flat = t_img.reshape(3, -1)

    scale = float(NUM_BINS - 1)
    s_bins = (s_flat * scale).round().clamp_(0.0, scale).to(torch.int64)
    t_bins = (t_flat * scale).round().clamp_(0.0, scale).to(torch.int64)

    s_w = s_mask_valid.reshape(1, -1).float().expand(3, -1)
    t_w = t_mask_valid.reshape(1, -1).float().expand(3, -1)

    src_hist = torch.full((3, NUM_BINS), 1e-6, device=device, dtype=torch.float32)
    tgt_hist = torch.full((3, NUM_BINS), 1e-6, device=device, dtype=torch.float32)
    src_hist.scatter_add_(1, s_bins, s_w)
    tgt_hist.scatter_add_(1, t_bins, t_w)

    src_cdf = torch.cumsum(src_hist, dim=1)
    src_cdf = src_cdf / src_cdf[:, -1:]
    tgt_cdf = torch.cumsum(tgt_hist, dim=1)
    tgt_cdf = tgt_cdf / tgt_cdf[:, -1:]

    # Linearly interpolated inverse-CDF LUT
    hi = torch.searchsorted(src_cdf, tgt_cdf, right=False).clamp_(0, NUM_BINS - 1)
    lo = (hi - 1).clamp_(0, NUM_BINS - 1)
    cdf_hi = torch.gather(src_cdf, 1, hi)
    cdf_lo = torch.gather(src_cdf, 1, lo)
    cdf_diff = cdf_hi - cdf_lo
    frac = torch.where(
        (hi > lo) & (cdf_diff > 1e-12),
        ((tgt_cdf - cdf_lo) / cdf_diff.clamp_min(1e-12)).clamp_(0.0, 1.0),
        torch.zeros_like(tgt_cdf),
    )
    lut = (lo.float() + frac * (hi - lo).float()) / scale

    # Smoothly map all pixels inside base_mask (including dark pupils/nostrils)
    t_pos = (t_flat * scale).clamp_(0.0, scale)
    idx0 = t_pos.floor().to(torch.int64)
    idx1 = (idx0 + 1).clamp_max(NUM_BINS - 1)
    w = t_pos - idx0.float()
    mapped = (
        torch.gather(lut, 1, idx0) * (1.0 - w) + torch.gather(lut, 1, idx1) * w
    ).view_as(t_img)
    matched_target = torch.where(base_mask.unsqueeze(0), mapped, t_img)

    # 4. Blend result in sRGB space based on the diffslider [0, 100]
    alpha = diffslider / 100.0
    final_image = (1.0 - alpha) * t_img + alpha * matched_target

    # 5. Scale back to [0, 255], round for uint8, clamp, and apply empty-mask guard
    final_scaled = final_image * 255.0
    if dtype == torch.uint8:
        final_scaled = final_scaled.round()
    final_image_out = torch.clamp(final_scaled, 0.0, 255.0).to(dtype=dtype)

    both_valid = (s_mask_valid.float().sum() > 0) & (t_mask_valid.float().sum() > 0)
    return torch.where(
        both_valid, final_image_out, target_image.to(device=device, dtype=dtype)
    )


@torch.no_grad()
def apply_reinhard_color_transfer(
    source_image: torch.Tensor,
    target_image: torch.Tensor,
    diffslider: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Unified Reinhard Statistical Color Transfer in LAB Space (zero-sync vectorized GPU).
    Safely ignores padding independently for source and target to prevent temporal flickering.
    """
    device = source_image.device

    # 1. Prepare Data & Normalize
    s_img = source_image.to(device, dtype=torch.float32) / 255.0
    t_img = target_image.to(device, dtype=torch.float32) / 255.0

    # 2. Base validity: Exclude pure black padding pixels INDEPENDENTLY
    s_valid = s_img.sum(dim=0) > 0.01
    t_valid = t_img.sum(dim=0) > 0.01

    # 3. Handle Optional Mask dynamically for both source and target
    if mask is not None:
        m = mask.to(device=device)
        if m.dim() == 3 and m.shape[0] == 1:
            m = m.squeeze(0)  # [H, W]
        m_bool = m > 0.05
        s_mask = m_bool & s_valid
        t_mask = m_bool & t_valid
    else:
        s_mask = s_valid
        t_mask = t_valid

    # 4. Batched LAB conversion when shapes match (1 fused call instead of 2)
    if s_img.shape == t_img.shape:
        st_lab = rgb_to_lab(torch.stack([s_img, t_img], dim=0), normalize=False)
        s_lab, t_lab = st_lab[0], st_lab[1]
    else:
        s_lab = rgb_to_lab(s_img.unsqueeze(0), normalize=False).squeeze(0)
        t_lab = rgb_to_lab(t_img.unsqueeze(0), normalize=False).squeeze(0)

    # 5. Branchless float-weighted mean & Bessel-corrected std (zero host syncs)
    s_w = s_mask.float().unsqueeze(0)  # (1, H, W)
    t_w = t_mask.float().unsqueeze(0)  # (1, H, W)

    s_cnt = s_w.sum()
    t_cnt = t_w.sum()

    # Fallback: if source has < 2 valid pixels, widen to full frame (matching original behavior)
    s_w = torch.where(s_cnt < 2.0, torch.ones_like(s_w), s_w)
    s_cnt = s_w.sum()

    s_cnt_safe = s_cnt.clamp_min(2.0)
    t_cnt_safe = t_cnt.clamp_min(2.0)

    s_mean = (s_lab * s_w).sum(dim=(1, 2), keepdim=True) / s_cnt_safe
    t_mean = (t_lab * t_w).sum(dim=(1, 2), keepdim=True) / t_cnt_safe

    s_var = (s_w * (s_lab - s_mean).pow(2)).sum(dim=(1, 2), keepdim=True) / (
        s_cnt_safe - 1.0
    )
    t_var = (t_w * (t_lab - t_mean).pow(2)).sum(dim=(1, 2), keepdim=True) / (
        t_cnt_safe - 1.0
    )

    s_std = torch.sqrt(s_var.clamp_min(0.0))
    t_std = torch.sqrt(t_var.clamp_min(0.0)) + 1e-6

    # 6. Apply Transfer globally to the Target
    t_lab_trans = (t_lab - t_mean) * (s_std / t_std) + s_mean

    # 7. Clamp LAB values to biological/visual limits to prevent artifacts
    t_lab_trans[0].clamp_(0.0, 100.0)  # L (Lightness)
    t_lab_trans[1].clamp_(-127.0, 127.0)  # A (Green-Red)
    t_lab_trans[2].clamp_(-127.0, 127.0)  # B (Blue-Yellow)

    # 8. Convert back to RGB and clamp
    result = lab_to_rgb(t_lab_trans, normalize=False)
    result = torch.clamp(result, 0.0, 1.0)

    # 9. Blend based on diffslider (preserve target_image.dtype) + branchless fallback
    alpha = diffslider / 100.0
    final = (1.0 - alpha) * t_img + alpha * result
    out = torch.clamp(final * 255.0, 0.0, 255.0).to(dtype=target_image.dtype)

    valid_transfer = (t_cnt >= 100.0) & (s_cnt >= 2.0)
    return torch.where(valid_transfer, out, target_image.to(device=device))


@torch.no_grad()
def apply_adain_color_transfer(
    source: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    blend_amount: float = 100.0,
    calc_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Applies statistical color transfer (AdaIN) from the target to the source in LAB space.
    Zero-sync vectorized GPU implementation with batched LAB conversion.
    """
    device = source.device
    dtype = source.dtype
    eps = 1e-6

    # 1. Normalize inputs to [0, 1] as float32 for precision math
    src_norm = source.to(device=device, dtype=torch.float32) / 255.0
    tgt_norm = target.to(device=device, dtype=torch.float32) / 255.0

    # Format blending mask securely
    mask_f32 = mask.to(device=device, dtype=torch.float32)
    if mask_f32.dim() == 2:
        mask_f32 = mask_f32.unsqueeze(0)

    # 2. Prepare the Calculation Mask (Statistics Core) without host sync
    if calc_mask is None:
        core_mask = -F.max_pool2d(
            -mask_f32.unsqueeze(0), kernel_size=31, stride=1, padding=15
        ).squeeze(0)

        calc_mask_core = (core_mask > 0.8).float()
        calc_mask_ready = torch.where(
            calc_mask_core.sum() < 100.0, mask_f32, calc_mask_core
        )
    else:
        calc_mask_ready = calc_mask.to(device=device, dtype=torch.float32)
        if calc_mask_ready.dim() == 2:
            calc_mask_ready = calc_mask_ready.unsqueeze(0)

    # Filter out pure black padding pixels INDEPENDENTLY for Source and Target
    s_non_black = (src_norm.sum(dim=0, keepdim=True) > 0.01).float()
    t_non_black = (tgt_norm.sum(dim=0, keepdim=True) > 0.01).float()

    s_calc_mask = calc_mask_ready * s_non_black
    t_calc_mask = calc_mask_ready * t_non_black

    s_raw_sum = torch.sum(s_calc_mask, dim=(1, 2), keepdim=True)
    t_raw_sum = torch.sum(t_calc_mask, dim=(1, 2), keepdim=True)
    valid_adain = (s_raw_sum >= 1.0) & (t_raw_sum >= 1.0)

    s_calc_mask_sum = s_raw_sum + eps
    t_calc_mask_sum = t_raw_sum + eps

    # 3. Batched LAB conversion when shapes match (1 fused call instead of 2)
    if src_norm.shape == tgt_norm.shape:
        st_lab = rgb_to_lab(torch.stack([src_norm, tgt_norm], dim=0), normalize=False)
        src_lab, tgt_lab = st_lab[0], st_lab[1]
    else:
        src_lab = rgb_to_lab(src_norm.unsqueeze(0), normalize=False).squeeze(0)
        tgt_lab = rgb_to_lab(tgt_norm.unsqueeze(0), normalize=False).squeeze(0)

    # 4. Compute Means and Variances strictly inside the INDEPENDENT core masks
    src_mean = (
        torch.sum(src_lab * s_calc_mask, dim=(1, 2), keepdim=True) / s_calc_mask_sum
    )
    tgt_mean = (
        torch.sum(tgt_lab * t_calc_mask, dim=(1, 2), keepdim=True) / t_calc_mask_sum
    )

    src_var = (
        torch.sum(s_calc_mask * (src_lab - src_mean) ** 2, dim=(1, 2), keepdim=True)
        / s_calc_mask_sum
    )
    tgt_var = (
        torch.sum(t_calc_mask * (tgt_lab - tgt_mean) ** 2, dim=(1, 2), keepdim=True)
        / t_calc_mask_sum
    )

    src_std = torch.sqrt(src_var + eps)
    tgt_std = torch.sqrt(tgt_var + eps)

    # 5. Apply AdaIN transformation globally in LAB space
    src_matched_lab = ((src_lab - src_mean) / src_std) * tgt_std + tgt_mean

    # 6. Clamp LAB values to valid biological/visual ranges to prevent artifacts
    src_matched_lab[0].clamp_(0.0, 100.0)  # L (Lightness)
    src_matched_lab[1].clamp_(-127.0, 127.0)  # A (Red/Green)
    src_matched_lab[2].clamp_(-127.0, 127.0)  # B (Blue/Yellow)

    # 7. Convert back to RGB
    src_matched_rgb = lab_to_rgb(src_matched_lab, normalize=False) * 255.0
    src_matched_rgb = torch.clamp(src_matched_rgb, 0.0, 255.0)

    # 8. Blend based on user amount and the SOFT APPLICATION MASK
    alpha = blend_amount / 100.0
    source_f32 = source.to(device=device, dtype=torch.float32)

    result = (src_matched_rgb * mask_f32 * alpha) + (
        source_f32 * (1.0 - (mask_f32 * alpha))
    )
    out = torch.clamp(result, 0.0, 255.0).to(dtype=dtype)
    return torch.where(valid_adain, out, source.to(device=source.device, dtype=dtype))


@torch.no_grad()
def apply_local_lab_color_correction(
    source_image: torch.Tensor,
    target_image: torch.Tensor,
    blend_amount: float = 100.0,
    chroma_sigma: float = 6.0,
    luma_sigma: float = 16.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Spatial low-frequency LAB color anchor for pixel-aligned image restoration/denoising.

    Preserves high-frequency detail from ``target_image`` while anchoring local low-frequency
    chrominance (a*, b*) and broad luminance (L*) to ``source_image`` via normalized
    Gaussian convolution (zero-sync GPU, padding-safe, strictly idempotent across passes).
    """
    device = target_image.device
    target_dtype = target_image.dtype

    s_img = (source_image.to(device=device, dtype=torch.float32) / 255.0).clamp_(
        0.0, 1.0
    )
    t_img = (target_image.to(device=device, dtype=torch.float32) / 255.0).clamp_(
        0.0, 1.0
    )

    if s_img.shape != t_img.shape:
        s_img = v2.functional.resize(
            s_img,
            [t_img.shape[-2], t_img.shape[-1]],
            interpolation=v2.InterpolationMode.BILINEAR,
            antialias=True,
        ).clamp_(0.0, 1.0)

    h, w = int(t_img.shape[-2]), int(t_img.shape[-1])
    min_dim = min(h, w)
    max_odd_k = max(1, (min_dim - 1) if (min_dim - 1) % 2 == 1 else (min_dim - 2))

    def _safe_odd_kernel(sigma: float) -> int:
        if sigma <= 0.0 or max_odd_k <= 1:
            return 1
        k = int(round(sigma * 4.0)) | 1
        return max(3, min(k, max_odd_k))

    chroma_k = _safe_odd_kernel(chroma_sigma)
    luma_k = _safe_odd_kernel(luma_sigma)

    # Single fused RGB -> LAB conversion for source and target
    st_lab = rgb_to_lab(torch.stack([s_img, t_img], dim=0), normalize=False)
    s_lab, t_lab = st_lab[0], st_lab[1]  # [3, H, W] each
    diff_lab = s_lab - t_lab

    # Exclude pure-black warp padding (and optional border-replicated warp stripes)
    # from normalized convolution so padded corners never bleed into valid face borders.
    valid = (s_img.sum(dim=0, keepdim=True) > 1e-3).float()  # [1, H, W]
    if valid_mask is not None:
        vm = valid_mask.to(device=device, dtype=torch.float32)
        if vm.dim() == 2:
            vm = vm.unsqueeze(0)
        elif vm.dim() == 4:
            vm = vm[0]
        if vm.shape[0] != 1:
            vm = vm[0:1]
        if vm.shape[-2:] != (h, w):
            vm = v2.functional.resize(
                vm,
                [h, w],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=False,
            )
        valid = valid * (vm > 0.5).float()

    if chroma_k > 1:
        ab_pack = torch.cat([diff_lab[1:3] * valid, valid], dim=0)  # [3, H, W]
        ab_blur = gaussian_blur_fast(ab_pack, chroma_k, chroma_sigma)
        diff_ab_lf = ab_blur[0:2] / ab_blur[2:3].clamp_min(1e-4)
    else:
        diff_ab_lf = diff_lab[1:3]

    if luma_k > 1:
        l_pack = torch.cat([diff_lab[0:1] * valid, valid], dim=0)  # [2, H, W]
        l_blur = gaussian_blur_fast(l_pack, luma_k, luma_sigma)
        diff_l_lf = l_blur[0:1] / l_blur[1:2].clamp_min(1e-4)
    else:
        diff_l_lf = diff_lab[0:1]

    out_l = (t_lab[0:1] + diff_l_lf).clamp_(0.0, 100.0)
    out_ab = (t_lab[1:3] + diff_ab_lf).clamp_(-127.0, 127.0)
    out_lab = torch.cat([out_l, out_ab], dim=0)

    matched_rgb = lab_to_rgb(out_lab, normalize=False).clamp_(0.0, 1.0)
    # Preserve target untouched in pure-black padded regions
    matched_rgb = torch.where(valid > 0.5, matched_rgb, t_img)

    alpha = max(0.0, min(1.0, float(blend_amount) / 100.0))
    final_rgb = (1.0 - alpha) * t_img + alpha * matched_rgb

    final_255 = final_rgb * 255.0
    if target_dtype == torch.uint8:
        final_255 = final_255.round_()
    return torch.clamp(final_255, 0.0, 255.0).to(dtype=target_dtype)


def transform_t(img, center, output_size, scale, rotation):
    device = img.device
    dtype = img.dtype
    img = pad_image_by_size(img, output_size)

    scale_ratio = scale
    rot_rad = torch.tensor(rotation * torch.pi / 180.0, device=device, dtype=dtype)
    cos_theta = torch.cos(rot_rad) * scale_ratio
    sin_theta = torch.sin(rot_rad) * scale_ratio

    a = cos_theta
    b = sin_theta
    c = -sin_theta
    d = cos_theta

    cx, cy = center
    cx = cx * scale_ratio
    cy = cy * scale_ratio
    tx = -cx
    ty = -cy
    tx_final = output_size / 2
    ty_final = output_size / 2
    tx_total = tx_final + a * tx + b * ty
    ty_total = ty_final + c * tx + d * ty

    M = torch.tensor([[a, b, tx_total], [c, d, ty_total]], dtype=dtype, device=device)
    img_batch = img.unsqueeze(0)
    grid = torch.nn.functional.affine_grid(
        M.unsqueeze(0), img_batch.size(), align_corners=False
    )
    cropped_batch = torch.nn.functional.grid_sample(
        img_batch, grid, align_corners=False, mode="bilinear"
    )
    cropped = cropped_batch.squeeze(0)

    return cropped, M


def trans_points2d_t(pts, M):
    if pts.dim() != 2 or pts.size(1) != 2:
        raise ValueError("pts deve essere un tensore 2D con dimensione (N, 2)")
    ones_column = torch.ones((pts.size(0), 1), dtype=pts.dtype, device=pts.device)
    homogeneous_pts = torch.cat([pts, ones_column], dim=1)
    transformed_pts = homogeneous_pts @ M.T

    return transformed_pts[:, :2]


def invertAffineTransform_t(M):
    if M.dim() == 2 and M.size() == (2, 3):
        M_H = torch.cat(
            [M, torch.tensor([[0, 0, 1]], device=M.device, dtype=M.dtype)], dim=0
        )
        IM_H = torch.inverse(M_H)
        IM = IM_H[:2, :]
    else:
        raise ValueError("M deve essere di dimensione (2, 3)")

    return IM


def get_face_orientation_t(face_size: float, lmk: torch.Tensor) -> torch.Tensor:
    assert lmk.shape == (5, 2), "lmk deve essere un tensore di forma (5, 2)"
    device = lmk.device
    device_key = str(device)

    # Thread-safe per-device reference template lookup (avoids mutating shared global across threads/devices)
    with _arcface_src_lock:
        cached_entry = _arcface_src_cache.get(device_key)
        if cached_entry is None:
            ref_src = arcface_src_cuda.to(device)
            _arcface_src_cache[device_key] = _cache_record_ready(ref_src)
        else:
            ref_src = None
    if cached_entry is not None:
        ref_src = _cache_wait_and_record(cached_entry)

    src_scaled = (face_size / 112.0) * ref_src  # Shape: (5, 2)

    # Compute centroids
    centroid_lmk = lmk.mean(dim=0, keepdim=True)  # Shape: (1, 2)
    centroid_src = src_scaled.mean(dim=0, keepdim=True)  # Shape: (1, 2)

    # Center landmarks
    lmk_centered = lmk - centroid_lmk  # Shape: (5, 2)
    src_centered = src_scaled - centroid_src  # Shape: (5, 2)

    # Calculate scaling factor securely
    norm_lmk = torch.norm(lmk_centered, dim=1).pow(2).sum().unsqueeze(0)
    norm_src = torch.norm(src_centered, dim=1).pow(2).sum().unsqueeze(0)

    # Avoid zero division risk
    scale = torch.sqrt(norm_src / (norm_lmk + 1e-8))

    lmk_scaled = lmk_centered * scale

    # Calculate covariance matrix
    covariance = torch.mm(src_centered.t(), lmk_scaled)  # Shape: (2, 2)

    # FIXED: Use modern torch.linalg.svd. Note that Vh is returned already transposed.
    U, S, Vh = torch.linalg.svd(covariance)

    # Calculate rotation matrix
    R = torch.mm(U, Vh)  # Shape: (2, 2)

    # Check determinant to ensure a valid rotation (no reflections)
    det = torch.linalg.det(R)
    if det < 0:
        U[:, -1] *= -1.0
        R = torch.mm(U, Vh)

    # Calculate angle in radians and convert to degrees
    angle_rad = torch.atan2(R[1, 0], R[0, 0])  # Shape (1,)
    angle_deg = torch.rad2deg(angle_rad)

    return angle_deg


def calculate_lmk_rotation_translation(source_landmarks, target_landmarks):
    """
    Calcola la matrice di rotazione e traslazione tra due insiemi di punti di landmark.

    :param source_landmarks: numpy array di dimensione (203, 2) o (203, 3) - Landmark sorgente.
    :param target_landmarks: numpy array di dimensione (203, 2) o (203, 3) - Landmark target.
    :return: (R, t) - Matrice di rotazione e vettore di traslazione.
    """

    # Step 1: Calcola i centri di massa di ciascun insieme di punti
    source_center = np.mean(source_landmarks, axis=0)
    target_center = np.mean(target_landmarks, axis=0)

    # Step 2: Centra i punti rispetto al centro di massa
    centered_source = source_landmarks - source_center
    centered_target = target_landmarks - target_center

    # Step 3: Calcola la matrice di covarianza
    covariance_matrix = np.dot(centered_source.T, centered_target)

    # Step 4: Applica la decomposizione SVD
    U, S, Vt = np.linalg.svd(covariance_matrix)

    # Step 5: Calcola la matrice di rotazione
    R = np.dot(Vt.T, U.T)

    # Step 6: Correggi eventuali riflessioni (per mantenere la det(R) = 1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)

    # Step 7: Calcola la traslazione
    t = target_center - np.dot(source_center, R)

    return R, t


def rotation_matrix_to_angle(R):
    """
    Converti la matrice di rotazione 2x2 in un angolo (in gradi).
    """
    # Calcola l'angolo di rotazione in radianti
    angle_rad = np.arctan2(R[1, 0], R[0, 0])  # Usando la matrice di rotazione
    # Converti l'angolo in gradi
    angle_deg = np.degrees(angle_rad)

    return angle_deg


def get_matrix_lmk_rotation_translation(R, t):
    """
    Combina la matrice di rotazione e il vettore di traslazione in un'istanza SimilarityTransform.

    :param R: Matrice di rotazione 2x2.
    :param t: Vettore di traslazione 2x1.
    :return: Istanza di SimilarityTransform con rotazione e traslazione.
    """
    # Estrai l'angolo di rotazione dalla matrice di rotazione
    rotation_angle = rotation_matrix_to_angle(R)

    # Crea un'istanza di SimilarityTransform usando l'angolo di rotazione e la traslazione
    t = trans.SimilarityTransform(rotation=np.radians(rotation_angle), translation=t)

    M = t.params[0:2]

    return M


def estimate_face_roll_angle_deg(kps_5: np.ndarray | None) -> float:
    """Estimate in-plane head roll in degrees ([-180, 180], 0 = upright).

    Uses the vertical eye-center -> mouth-center axis as the primary orientation
    cue because it remains reliable even at 80+ degree side profiles where the
    two eyes overlap or collapse horizontally.
    """
    if kps_5 is None:
        return 0.0
    pts = np.asarray(kps_5, dtype=np.float64)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return 0.0

    eye_center = 0.5 * (pts[0] + pts[1])
    mouth_center = 0.5 * (pts[3] + pts[4])
    vertical_axis = mouth_center - eye_center
    vertical_len = float(np.hypot(vertical_axis[0], vertical_axis[1]))
    if vertical_len > 1e-3:
        # Image +Y points down: upright face has vertical_axis = (0, +d) -> 0 deg.
        # Clockwise tilt moves mouth left (-dx) relative to eyes -> positive roll.
        return float(math.degrees(math.atan2(-vertical_axis[0], vertical_axis[1])))

    eye_axis = pts[1] - pts[0]
    eye_len = float(np.hypot(eye_axis[0], eye_axis[1]))
    if eye_len > 1e-3:
        return float(math.degrees(math.atan2(eye_axis[1], eye_axis[0])))
    return 0.0


def validate_refined_kps5(
    refined_kps5: np.ndarray | None,
    face_bbox: np.ndarray | None,
    original_kps5: np.ndarray | None = None,
    all_face_bboxes: Sequence[np.ndarray] | None = None,
    face_index: int = -1,
    landmark_scores: np.ndarray | None = None,
    min_landmark_score: float = 0.25,
) -> bool:
    """Validate refined 5-point landmarks before overwriting detector keypoints.

    Guards against three failure modes without comparing incompatible heatmap
    peak scores against face-detector confidence scores:
    1. Very low landmark confidence / non-finite / collapsed coordinates.
    2. Spatial drift outside the owning face bounding box or far from original kps.
    3. Neighbor hijacking where landmarks snap onto an adjacent/embracing face.
    """
    if refined_kps5 is None:
        return False
    refined = np.asarray(refined_kps5, dtype=np.float32)
    if refined.shape != (5, 2) or not np.all(np.isfinite(refined)):
        return False
    if not np.any(refined != 0.0):
        return False

    if landmark_scores is not None:
        scores_arr = np.asarray(landmark_scores, dtype=np.float32).reshape(-1)
        valid_scores = scores_arr[np.isfinite(scores_arr)]
        if valid_scores.size > 0 and float(np.mean(valid_scores)) < float(
            min_landmark_score
        ):
            return False

    if face_bbox is None:
        return True
    bbox = np.asarray(face_bbox, dtype=np.float32).reshape(-1)
    if bbox.size < 4 or not np.all(np.isfinite(bbox[:4])):
        return True

    bx1, by1, bx2, by2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bbox_w = max(1.0, bx2 - bx1)
    bbox_h = max(1.0, by2 - by1)
    max_side = max(bbox_w, bbox_h)
    own_center = np.array([0.5 * (bx1 + bx2), 0.5 * (by1 + by2)], dtype=np.float32)

    refined_center = np.mean(refined, axis=0)
    margin_x = max(0.25 * bbox_w, 8.0)
    margin_y = max(0.25 * bbox_h, 8.0)
    if not (
        (bx1 - margin_x) <= refined_center[0] <= (bx2 + margin_x)
        and (by1 - margin_y) <= refined_center[1] <= (by2 + margin_y)
    ):
        return False

    points_inside = (
        (refined[:, 0] >= (bx1 - margin_x))
        & (refined[:, 0] <= (bx2 + margin_x))
        & (refined[:, 1] >= (by1 - margin_y))
        & (refined[:, 1] <= (by2 + margin_y))
    )
    if int(np.sum(points_inside)) < 3:
        return False

    original_center: np.ndarray | None = None
    if original_kps5 is not None:
        orig = np.asarray(original_kps5, dtype=np.float32)
        if (
            orig.shape == (5, 2)
            and np.all(np.isfinite(orig))
            and float(np.max(np.ptp(orig, axis=0))) >= 1e-2
        ):
            original_center = np.mean(orig, axis=0)
            center_shift = float(np.linalg.norm(refined_center - original_center))
            if center_shift > 0.45 * max_side:
                return False

    if all_face_bboxes is not None and len(all_face_bboxes) > 1:
        dist_refined_to_own = float(np.linalg.norm(refined_center - own_center))
        for other_idx, other_raw in enumerate(all_face_bboxes):
            if other_idx == face_index or other_raw is None:
                continue
            other_box = np.asarray(other_raw, dtype=np.float32).reshape(-1)
            if other_box.size < 4 or not np.all(np.isfinite(other_box[:4])):
                continue
            ox1, oy1, ox2, oy2 = (
                float(other_box[0]),
                float(other_box[1]),
                float(other_box[2]),
                float(other_box[3]),
            )
            in_neighbor_box = (
                ox1 <= refined_center[0] <= ox2 and oy1 <= refined_center[1] <= oy2
            )
            if not in_neighbor_box:
                continue
            neighbor_center = np.array(
                [0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)], dtype=np.float32
            )
            dist_refined_to_neighbor = float(
                np.linalg.norm(refined_center - neighbor_center)
            )
            if dist_refined_to_neighbor < dist_refined_to_own:
                if original_center is None:
                    return False
                dist_orig_to_own = float(np.linalg.norm(original_center - own_center))
                dist_orig_to_neighbor = float(
                    np.linalg.norm(original_center - neighbor_center)
                )
                if dist_orig_to_own <= dist_orig_to_neighbor:
                    return False

    return True


def calc_face_yaw_pitch(kps):
    """
    Estimates the Yaw (Left/Right) and Pitch (Up/Down) angles based on 5 landmarks.
    De-rolls landmarks by the eye-line vector first so tilted/lying heads do not
    corrupt yaw or pitch, while preserving the exact pseudo-degree scale for
    upright faces. Falls back to the eye-to-mouth vertical axis in extreme
    profiles where the two eyes overlap or cross horizontally.
    """
    # kps order: 0:Left Eye, 1:Right Eye, 2:Nose, 3:Left Mouth, 4:Right Mouth
    le = np.asarray(kps[0], dtype=np.float64)
    re = np.asarray(kps[1], dtype=np.float64)
    n = np.asarray(kps[2], dtype=np.float64)
    lm = np.asarray(kps[3], dtype=np.float64)
    rm = np.asarray(kps[4], dtype=np.float64)

    eye_center = 0.5 * (le + re)
    mouth_center = 0.5 * (lm + rm)
    vertical_vec = mouth_center - eye_center
    vertical_len = float(np.hypot(vertical_vec[0], vertical_vec[1]))

    eye_vec = re - le
    eye_dist = float(np.hypot(eye_vec[0], eye_vec[1]))

    use_vertical_basis = (
        np.isfinite(vertical_len)
        and vertical_len > 1e-6
        and (not np.isfinite(eye_dist) or eye_dist < 0.25 * vertical_len)
    )

    if use_vertical_basis:
        # Extreme side profile: derive orthonormal head frame from eye->mouth axis
        # so collapsed/crossed eyes cannot flip the basis by 90-180 degrees.
        # Uses 2 * nose_offset_x / (0.25 * vertical_len) so yaw is continuous
        # across the eye_dist == 0.25 * vertical_len switch boundary.
        v = vertical_vec / vertical_len
        u = np.array([v[1], -v[0]], dtype=np.float64)
        nose_offset_x = float(np.dot(n - eye_center, u))
        yaw_scale = 0.25 * vertical_len + 1e-6
        yaw = float(np.clip((2.0 * nose_offset_x / yaw_scale) * 90.0, -90.0, 90.0))
    else:
        if not np.isfinite(eye_dist) or eye_dist < 1e-6:
            return 0.0, 0.0
        # Local head-aligned orthonormal basis: u = local right, v = local down
        u = eye_vec / eye_dist
        v = np.array([-u[1], u[0]], dtype=np.float64)

        # --- YAW CALCULATION (Left - Right) in de-rolled head frame ---
        dist_n_le = float(np.dot(n - le, u))
        dist_re_n = eye_dist - dist_n_le
        diff = dist_n_le - dist_re_n
        sum_dist = eye_dist + 1e-6
        yaw = float(np.clip((diff / sum_dist) * 90.0, -90.0, 90.0))

    # --- PITCH CALCULATION (Up - Down) in de-rolled head frame ---
    dist_eye_nose = float(np.dot(n - eye_center, v))
    dist_nose_mouth = float(np.dot(mouth_center - n, v))

    denom = dist_nose_mouth + 1e-6 if dist_nose_mouth >= 0.0 else dist_nose_mouth - 1e-6
    ratio = dist_eye_nose / denom
    pitch = float(np.clip((1.0 - ratio) * 90.0, -90.0, 90.0))

    return yaw, pitch
