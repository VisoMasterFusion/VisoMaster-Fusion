"""Shared VR spherical face detection, undistorted perspective cropping, and embedding helper.

Used by:
- ``card_actions.find_target_faces`` (Find Faces, Auto-Swap, Batch Images "All Faces")
- ``issue_scanner.IssueScanner`` (offline "Scan Bad Frames" in VR mode)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torchvision

from app.helpers.miscellaneous import resolve_detector_input_size
from app.helpers.vr_geometry import (
    VRGeometry,
    rays_to_frame_pixels,
    vr_rotation_matrix_np,
)
from app.helpers.vr_utils import EquirectangularConverter
from app.processors.utils.faceutil import FaceAlignmentError

VR_FOV_SCALE_FACTOR: float = 1.5
VR_TILE_FOV_DEG: float = 90.0
VR_EYE_MODE_TB: str = "Both Eyes (TB)"
VR_STEREO_EPIPOLAR_PHI_TOL_DEG: float = 10.0
VR_STEREO_EPIPOLAR_THETA_TOL_DEG: float = 15.0
VR_STEREO_COSINE_SIM_THRESHOLD: float = 0.85


@dataclass
class VRFaceDetection:
    """Structured result for a single face detected in a VR frame."""

    bbox: np.ndarray
    kps_5: np.ndarray
    cropped_face_rgb_chw: torch.Tensor
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    theta: float = 0.0
    phi: float = 0.0
    fov: float = 60.0
    is_left_eye: bool | None = None
    score: float = 1.0
    kps_all: np.ndarray | None = None
    cropped_thumbnail_hwc: torch.Tensor | None = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def _resolve_runner_and_device(
    models_processor: Any,
    img_rgb_chw: torch.Tensor,
    function_worker: Any = None,
) -> tuple[Any, torch.device | str]:
    """Resolve the inference runner (with run_detect / run_detect_landmark / run_recognize_direct)
    and target torch device from either a function_worker, models_processor, or test double."""
    runner = function_worker
    if runner is None:
        if hasattr(models_processor, "run_detect"):
            runner = models_processor
        elif hasattr(models_processor, "function_worker"):
            runner = models_processor.function_worker
        elif hasattr(models_processor, "main_window") and hasattr(
            models_processor.main_window, "function_worker"
        ):
            runner = models_processor.main_window.function_worker
        else:
            runner = models_processor

    device = getattr(models_processor, "device", None)
    if device is None and hasattr(runner, "models_processor"):
        device = getattr(runner.models_processor, "device", None)
    if device is None:
        device = img_rgb_chw.device
    return runner, device


def _resolve_crop_resolution(
    control: Mapping[str, Any],
    geometry: VRGeometry,
    dynamic_fov_deg: float | None = None,
) -> int:
    """Resolve VR perspective crop resolution from UI setting ('Auto', '512', '768', '1024')."""
    raw = str(control.get("VR180CropResolutionSelection", "512")).strip()
    if raw.lower() == "auto":
        if dynamic_fov_deg is not None and dynamic_fov_deg > 0.0:
            est_px = dynamic_fov_deg / max(geometry.deg_per_pixel, 1e-6)
        else:
            est_px = float(min(geometry.eye_width, geometry.frame_height))
        if est_px >= 900.0:
            return 1024
        if est_px >= 640.0:
            return 768
        return 512
    try:
        res = int(raw)
        return res if res > 0 else 512
    except (TypeError, ValueError):
        return 512


def _norm_bboxes(arr: Any) -> np.ndarray:
    """Normalize detector bbox output into a 2-D float32 array (N, 4|5) or empty (0, 4)."""
    if arr is None:
        return np.empty((0, 4), dtype=np.float32)
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr, dtype=np.float32)
    else:
        arr = arr.astype(np.float32, copy=False)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if arr.ndim == 1 and arr.shape[0] in (4, 5):
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] < 4:
        return np.empty((0, 4), dtype=np.float32)
    return arr


def _rodrigues_np(axis_angle: np.ndarray) -> np.ndarray:
    """Compute a 3x3 rotation matrix from an axis-angle vector (Rodrigues formula)."""
    angle = float(np.linalg.norm(axis_angle))
    if angle < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = axis_angle / angle
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _project_crop_bbox_to_frame(
    bbox_crop: np.ndarray,
    theta: float,
    phi: float,
    fov: float,
    crop_size: int,
    geometry: VRGeometry,
    is_left_eye: bool | None,
) -> np.ndarray | None:
    """Project a crop-space bounding box back to frame pixel coordinates."""
    rot_theta = geometry.rotation_theta(theta, is_left_eye)
    R = vr_rotation_matrix_np(rot_theta, phi)

    w_len = math.tan(math.radians(fov / 2.0))
    x1_c, y1_c, x2_c, y2_c = (
        float(bbox_crop[0]),
        float(bbox_crop[1]),
        float(bbox_crop[2]),
        float(bbox_crop[3]),
    )
    mx_c = (x1_c + x2_c) / 2.0
    my_c = (y1_c + y2_c) / 2.0

    sample_pts = (
        (x1_c, y1_c),
        (mx_c, y1_c),
        (x2_c, y1_c),
        (x1_c, my_c),
        (mx_c, my_c),
        (x2_c, my_c),
        (x1_c, y2_c),
        (mx_c, y2_c),
        (x2_c, y2_c),
    )

    denom = max(float(crop_size - 1), 1.0)
    rays = np.empty((len(sample_pts), 3), dtype=np.float32)
    for i, (u, v) in enumerate(sample_pts):
        px_norm = 2.0 * u / denom - 1.0
        py_norm = 2.0 * v / denom - 1.0
        d = np.array([1.0, w_len * px_norm, -w_len * py_norm], np.float64)
        rays[i] = R @ (d / np.linalg.norm(d))

    x_px_t, y_px_t = rays_to_frame_pixels(torch.from_numpy(rays), geometry, is_left_eye)
    x_pxs = x_px_t.numpy()
    y_pxs = y_px_t.numpy()

    x_lo, x_hi = geometry.eye_x_bounds(is_left_eye)
    if hasattr(geometry, "eye_y_bounds"):
        y_lo, y_hi = geometry.eye_y_bounds(is_left_eye)
    else:
        y_lo, y_hi = 0.0, float(geometry.frame_height - 1)

    eye_w = max(1.0, float(x_hi - x_lo + 1.0))
    if (
        getattr(geometry, "wraps_longitude", False)
        and float(x_pxs.max() - x_pxs.min()) > eye_w * 0.5
    ):
        x_center = float(x_pxs[4])
        x_unwrapped = np.where(
            x_pxs - x_center > eye_w * 0.5,
            x_pxs - eye_w,
            x_pxs,
        )
        x_unwrapped = np.where(
            x_unwrapped - x_center < -eye_w * 0.5,
            x_unwrapped + eye_w,
            x_unwrapped,
        )
        x_pxs = x_unwrapped

    x1_eq = float(np.clip(x_pxs.min(), x_lo, x_hi))
    y1_eq = float(np.clip(y_pxs.min(), y_lo, y_hi))
    x2_eq = float(np.clip(x_pxs.max(), x_lo, x_hi))
    y2_eq = float(np.clip(y_pxs.max(), y_lo, y_hi))

    if x2_eq - x1_eq < 2.0 or y2_eq - y1_eq < 2.0:
        return None
    return np.array([x1_eq, y1_eq, x2_eq, y2_eq], dtype=np.float32)


def project_frame_bbox_to_perspective_crop(
    bbox_frame: np.ndarray,
    theta: float,
    phi: float,
    fov: float,
    crop_size: int,
    geometry: VRGeometry,
    is_left_eye: bool | None,
) -> np.ndarray | None:
    """Project an equirectangular/fisheye frame bbox into perspective crop pixels.

    Replaces the full-crop dummy box so landmark detectors target only the
    centered face instead of snapping onto an embracing neighbor inside the 1.5x
    FOV perspective crop.
    """
    if bbox_frame is None or len(bbox_frame) < 4 or crop_size <= 0 or fov <= 0.0:
        return None

    x1_f, y1_f, x2_f, y2_f = (float(v) for v in bbox_frame[:4])
    if x2_f <= x1_f or y2_f <= y1_f:
        return None

    mx_f = 0.5 * (x1_f + x2_f)
    my_f = 0.5 * (y1_f + y2_f)
    sample_pts = (
        (x1_f, y1_f),
        (mx_f, y1_f),
        (x2_f, y1_f),
        (x1_f, my_f),
        (mx_f, my_f),
        (x2_f, my_f),
        (x1_f, y2_f),
        (mx_f, y2_f),
        (x2_f, y2_f),
    )

    rot_theta = geometry.rotation_theta(theta, is_left_eye)
    R_inv = vr_rotation_matrix_np(rot_theta, phi).T
    w_len = math.tan(math.radians(fov / 2.0))
    if w_len <= 1e-9:
        return None

    x_lo, x_hi = geometry.eye_x_bounds(is_left_eye)
    if hasattr(geometry, "eye_y_bounds"):
        y_lo, y_hi = geometry.eye_y_bounds(is_left_eye)
    else:
        y_lo, y_hi = 0.0, float(geometry.frame_height - 1)
    if is_left_eye is True:
        if getattr(geometry, "is_sbs", False):
            x_hi = min(x_hi, float(geometry.eye_width) - 1e-3)
        if getattr(geometry, "is_tb", False):
            y_hi = min(y_hi, float(geometry.eye_height) - 1e-3)

    scale_px = 0.5 * float(max(crop_size - 1, 1))
    us: list[float] = []
    vs: list[float] = []
    for px, py in sample_pts:
        px_c = float(np.clip(px, x_lo, x_hi))
        py_c = float(np.clip(py, y_lo, y_hi))
        pt_theta, pt_phi = geometry.pixel_to_theta_phi(px_c, py_c)
        pt_rot_theta = math.radians(geometry.rotation_theta(pt_theta, is_left_eye))
        pt_phi_rad = math.radians(pt_phi)
        cos_phi = math.cos(pt_phi_rad)
        ray_world = np.array(
            [
                cos_phi * math.cos(pt_rot_theta),
                cos_phi * math.sin(pt_rot_theta),
                math.sin(pt_phi_rad),
            ],
            dtype=np.float64,
        )
        ray_cam = R_inv @ ray_world
        if ray_cam[0] <= 1e-4:
            continue
        u_norm = ray_cam[1] / (ray_cam[0] * w_len)
        v_norm = -ray_cam[2] / (ray_cam[0] * w_len)
        us.append((u_norm + 1.0) * scale_px)
        vs.append((v_norm + 1.0) * scale_px)

    if len(us) < 2:
        return None

    pad = max(1.0, float(crop_size) * 0.01)
    cx1 = float(np.clip(min(us), pad, float(crop_size) - pad))
    cy1 = float(np.clip(min(vs), pad, float(crop_size) - pad))
    cx2 = float(np.clip(max(us), pad, float(crop_size) - pad))
    cy2 = float(np.clip(max(vs), pad, float(crop_size) - pad))

    if (cx2 - cx1) < 8.0 or (cy2 - cy1) < 8.0:
        return None
    return np.array([cx1, cy1, cx2, cy2], dtype=np.float32)


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Standard cosine similarity in [-1, 1] between two embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float32).ravel()
    b = np.asarray(vec_b, dtype=np.float32).ravel()
    if a.size == 0 or a.size != b.size:
        return -1.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return -1.0
    return float(np.dot(a, b) / denom)


def _is_top_bottom_mode(control: Mapping[str, Any], geometry: VRGeometry) -> bool:
    return bool(
        getattr(geometry, "is_tb", False)
        or str(control.get("VR180EyeModeSelection", "")) == VR_EYE_MODE_TB
    )


def _unpack_detect_bboxes_with_scores(result: Any) -> np.ndarray:
    """Normalize run_detect tuple (3- or 4-tuple) into (N, 5) float32 array with sanitized scores."""
    if not result:
        return np.empty((0, 4), dtype=np.float32)
    arr = _norm_bboxes(result[0])
    if arr.shape[0] > 0 and arr.shape[1] == 4:
        scores: np.ndarray | None = None
        if len(result) >= 4 and result[3] is not None:
            raw_scores = np.asarray(result[3], dtype=np.float32).reshape(-1)
            if raw_scores.shape[0] == arr.shape[0]:
                scores = np.where(
                    np.isfinite(raw_scores), raw_scores, np.float32(0.9)
                ).astype(np.float32, copy=False)
        if scores is None:
            scores = np.full((arr.shape[0],), 0.9, dtype=np.float32)
        arr = np.hstack([arr, scores[:, np.newaxis]])
    elif arr.shape[0] > 0 and arr.shape[1] >= 5:
        arr = arr[:, :5].copy()
        arr[:, 4] = np.where(np.isfinite(arr[:, 4]), arr[:, 4], np.float32(0.9))
    return arr


def _vstack_bboxes(pieces: Sequence[np.ndarray]) -> np.ndarray:
    """Stack non-empty (N, 4|5) bbox arrays safely after normalizing column count to 5."""
    normalized: list[np.ndarray] = []
    for p in pieces:
        if p is None:
            continue
        arr = _norm_bboxes(p)
        if arr.shape[0] == 0:
            continue
        if arr.shape[1] == 4:
            arr = np.hstack([arr, np.full((arr.shape[0], 1), 0.9, dtype=np.float32)])
        elif arr.shape[1] > 5:
            arr = arr[:, :5]
        normalized.append(arr)
    return np.vstack(normalized) if normalized else np.empty((0, 4), dtype=np.float32)


def _tile_border_centrality_weight(bbox_tile: np.ndarray, crop_size: int) -> float:
    """Return [0.60, 1.0] weight favoring centered unclipped tile detections."""
    margin = max(0.04 * float(crop_size), 1.0)
    x1, y1, x2, y2 = (float(v) for v in bbox_tile[:4])
    min_clearance = min(x1, y1, float(crop_size) - x2, float(crop_size) - y2)
    if min_clearance >= margin:
        return 1.0
    t = float(np.clip(min_clearance / margin, 0.0, 1.0))
    return 0.60 + 0.40 * t


def _pairwise_containment(
    boxes_a: torch.Tensor, boxes_b: torch.Tensor
) -> torch.Tensor:
    """Compute inter_area / min(area_a, area_b) matrix of shape (Na, Nb)."""
    lt = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = ((boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])).clamp(
        min=1e-6
    )
    area_b = ((boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])).clamp(
        min=1e-6
    )
    min_area = torch.minimum(area_a[:, None], area_b[None, :]).clamp(min=1e-6)
    return inter / min_area


def _pairwise_area_ratio(
    boxes_a: torch.Tensor, boxes_b: torch.Tensor
) -> torch.Tensor:
    """Compute min(area_a, area_b) / max(area_a, area_b) matrix of shape (Na, Nb)."""
    area_a = ((boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])).clamp(
        min=1e-6
    )
    area_b = ((boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])).clamp(
        min=1e-6
    )
    min_area = torch.minimum(area_a[:, None], area_b[None, :])
    max_area = torch.maximum(area_a[:, None], area_b[None, :]).clamp(min=1e-6)
    return min_area / max_area


def _is_plausible_target_crop_bbox(bbox: np.ndarray | None, crop_size: int) -> bool:
    if bbox is None or len(bbox) < 4 or not np.all(np.isfinite(bbox[:4])):
        return False
    bw = float(bbox[2] - bbox[0])
    bh = float(bbox[3] - bbox[1])
    cs = float(crop_size)
    if bw < 0.05 * cs or bh < 0.05 * cs or bw > 0.98 * cs or bh > 0.98 * cs:
        return False
    cx = 0.5 * float(bbox[0] + bbox[2])
    cy = 0.5 * float(bbox[1] + bbox[3])
    half = 0.5 * cs
    return abs(cx - half) <= 0.30 * cs and abs(cy - half) <= 0.30 * cs


def _is_duplicate_of_target_crop_bbox(
    nb_box: np.ndarray, target_box: np.ndarray
) -> bool:
    tx1, ty1, tx2, ty2 = (float(v) for v in target_box[:4])
    nx1, ny1, nx2, ny2 = (float(v) for v in nb_box[:4])
    tw, th = max(tx2 - tx1, 1.0), max(ty2 - ty1, 1.0)
    nw, nh = max(nx2 - nx1, 1.0), max(ny2 - ny1, 1.0)
    inter = max(0.0, min(tx2, nx2) - max(tx1, nx1)) * max(
        0.0, min(ty2, ny2) - max(ty1, ny1)
    )
    union = tw * th + nw * nh - inter
    if inter / max(union, 1e-6) >= 0.50:
        return True
    dist = math.hypot(
        0.5 * (tx1 + tx2) - 0.5 * (nx1 + nx2),
        0.5 * (ty1 + ty2) - 0.5 * (ny1 + ny2),
    )
    return dist < 0.25 * max(tw, th)


def _is_valid_phase1_kps5(
    kps5: Any,
    crop_size: int,
    target_bbox: np.ndarray,
    neighbor_bboxes: Sequence[np.ndarray],
) -> bool:
    arr = np.asarray(kps5, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] > 0:
        arr = arr[0]
    if arr.shape != (5, 2) or not np.all(np.isfinite(arr)):
        return False
    # Reject all-zero or collapsed/degenerate landmark sets
    if float(np.ptp(arr[:, 0])) < 2.0 or float(np.ptp(arr[:, 1])) < 2.0:
        return False
    cs = float(crop_size)
    lo, hi = -0.10 * cs, 1.10 * cs
    if float(arr.min()) < lo or float(arr.max()) > hi:
        return False
    if neighbor_bboxes:
        cx = float(arr[:, 0].mean())
        cy = float(arr[:, 1].mean())
        tx1, ty1, tx2, ty2 = (float(v) for v in target_bbox[:4])
        if not ((tx1 <= cx <= tx2) and (ty1 <= cy <= ty2)):
            for nb in neighbor_bboxes:
                nx1, ny1, nx2, ny2 = (float(v) for v in nb[:4])
                if (nx1 <= cx <= nx2) and (ny1 <= cy <= ny2):
                    return False
    return True


def _run_nms(
    bboxes: np.ndarray, device: torch.device | str, iou_threshold: float
) -> np.ndarray:
    """Run torchvision NMS on (N, 4|5) bboxes on CPU (avoids CUDA H2D/D2H sync)."""
    if bboxes.ndim != 2 or bboxes.shape[0] <= 1:
        return bboxes
    boxes_t = torch.from_numpy(bboxes[:, :4].astype(np.float32, copy=False))
    if bboxes.shape[1] >= 5:
        scores_t = torch.from_numpy(bboxes[:, 4].astype(np.float32, copy=False)).clamp(
            min=1e-6
        )
    else:
        scores_t = (
            (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
        ).clamp(min=0.0)
    keep = torchvision.ops.nms(boxes_t, scores_t, iou_threshold=iou_threshold)
    return bboxes[keep.numpy()]


def _deduplicate_stereo_detections(
    detections: list[VRFaceDetection],
    geometry: VRGeometry,
) -> list[VRFaceDetection]:
    """Deduplicate matching left/right eye stereo pairs so each person appears once."""
    if not geometry.both_eyes or len(detections) <= 1:
        return detections

    # Prefer higher confidence score; break ties by keeping left eye first.
    ordered = sorted(
        detections,
        key=lambda d: (float(d.score), 1 if d.is_left_eye else 0),
        reverse=True,
    )

    kept: list[VRFaceDetection] = []
    for cand in ordered:
        is_dup = False
        for existing in kept:
            if (
                cand.is_left_eye is None
                or existing.is_left_eye is None
                or cand.is_left_eye == existing.is_left_eye
            ):
                continue

            # N-H12: Compute epipolar geometric match first (with 360 deg wrap),
            # then use shared embeddings to avoid merging distinct nearby people
            # while still deduplicating close-up stereo parallax (cos 0.40..0.84).
            expected_theta = geometry.partner_theta(
                existing.theta, existing.is_left_eye
            )
            if getattr(geometry, "wraps_longitude", False):
                theta_diff = abs((cand.theta - expected_theta + 180.0) % 360.0 - 180.0)
            else:
                theta_diff = abs(cand.theta - expected_theta)
            phi_diff = abs(cand.phi - existing.phi)
            epipolar_match = (
                phi_diff <= VR_STEREO_EPIPOLAR_PHI_TOL_DEG
                and theta_diff <= VR_STEREO_EPIPOLAR_THETA_TOL_DEG
            )

            shared_sims: list[float] = []
            for model_name, cand_emb in cand.embeddings.items():
                existing_emb = existing.embeddings.get(model_name)
                if existing_emb is not None:
                    shared_sims.append(_cosine_similarity(cand_emb, existing_emb))

            if epipolar_match:
                if not shared_sims or max(shared_sims) >= 0.4:
                    is_dup = True
                    break
            elif (
                phi_diff <= 30.0
                and theta_diff <= 45.0
                and shared_sims
                and max(shared_sims) >= VR_STEREO_COSINE_SIM_THRESHOLD
            ):
                is_dup = True
                break

        if not is_dup:
            kept.append(cand)

    return kept


@torch.no_grad()
def detect_and_embed_vr_faces(
    models_processor: Any,
    img_rgb_chw: torch.Tensor,
    control: Mapping[str, Any],
    *,
    extract_embeddings: bool = True,
    recognition_models: Sequence[str] | None = None,
    deduplicate_stereo: bool = True,
    function_worker: Any = None,
    similarity_type: str = "Auto",
    is_cancelled: Callable[[], bool] | None = None,
    skip_tiles_if_all_matched: Callable[[list[VRFaceDetection]], bool] | None = None,
) -> list[VRFaceDetection]:
    """Detect faces in a VR spherical frame, extract undistorted perspective crops,
    refine 5-point landmarks on the undistorted crops, and optionally compute ArcFace embeddings.

    Args:
        models_processor: FunctionWorker or ModelsProcessor (or test double) providing
            ``run_detect``, ``run_detect_landmark``, and ``run_recognize_direct``.
        img_rgb_chw: Input VR frame tensor of shape ``(3, H, W)`` uint8 RGB.
        control: Control dictionary containing VR and detector settings.
        extract_embeddings: If True, compute ArcFace embeddings on each undistorted crop.
        recognition_models: Optional list of recognition model names to compute embeddings for.
            Defaults to ``[control.get("RecognitionModelSelection", "Inswapper128ArcFace")]``.
        deduplicate_stereo: If True and in stereo mode, collapse matching L/R stereo pairs.
        function_worker: Optional explicit FunctionWorker runner.
        similarity_type: Similarity alignment type passed to ``run_recognize_direct``.

    Returns:
        List of :class:`VRFaceDetection` entries.
    """
    if img_rgb_chw is None or img_rgb_chw.ndim != 3 or img_rgb_chw.numel() == 0:
        return []

    runner, device = _resolve_runner_and_device(
        models_processor, img_rgb_chw, function_worker=function_worker
    )
    frame_h = int(img_rgb_chw.shape[1])
    frame_w = int(img_rgb_chw.shape[2])

    control_dict = dict(control)
    geometry = VRGeometry.from_control(control_dict, frame_h, frame_w)
    is_tb = _is_top_bottom_mode(control_dict, geometry)

    det_mode = str(control_dict.get("DetectorModelSelection", "RetinaFace"))
    det_input_size = resolve_detector_input_size(control_dict, det_mode)
    det_max = int(control_dict.get("MaxFacesToDetectSlider", 20))
    det_score = float(control_dict.get("DetectorScoreSlider", 50)) / 100.0
    lm_mode = str(control_dict.get("LandmarkDetectModelSelection", "203"))
    lm_score = float(control_dict.get("LandmarkDetectScoreSlider", 50)) / 100.0
    use_mean_eyes = bool(control_dict.get("LandmarkMeanEyesToggle", False))
    vr_max_fov = float(control_dict.get("VR180MaxFOVSlider", 120))

    def _run_det(
        tensor: torch.Tensor, rotation_angles: Sequence[int] = (0,)
    ) -> np.ndarray:
        det_kwargs = dict(
            max_num=det_max,
            score=det_score,
            input_size=det_input_size,
            use_landmark_detection=False,
            landmark_detect_mode=lm_mode,
            landmark_score=lm_score,
            from_points=False,
            rotation_angles=list(rotation_angles),
            use_mean_eyes=use_mean_eyes,
            bypass_bytetrack=True,
        )
        try:
            res = runner.run_detect(
                tensor,
                det_mode,
                return_scores=True,
                **det_kwargs,
            )
        except TypeError:
            res = runner.run_detect(
                tensor,
                det_mode,
                **det_kwargs,
            )
        return _unpack_detect_bboxes_with_scores(res)

    # 1. Per-eye or full-frame detection
    if geometry.both_eyes and is_tb:
        half_h = frame_h // 2
        top_bboxes = _run_det(img_rgb_chw[:, :half_h, :])
        bot_bboxes = _run_det(img_rgb_chw[:, half_h:, :])
        if bot_bboxes.shape[0] > 0:
            bot_bboxes = bot_bboxes.copy()
            bot_bboxes[:, 1] += half_h
            bot_bboxes[:, 3] += half_h
        pieces = [b for b in (top_bboxes, bot_bboxes) if b.shape[0] > 0]
        bboxes_eq_np = _vstack_bboxes(pieces)
    elif geometry.both_eyes:
        half_w = frame_w // 2
        left_bboxes = _run_det(img_rgb_chw[:, :, :half_w])
        right_bboxes = _run_det(img_rgb_chw[:, :, half_w:])
        if right_bboxes.shape[0] > 0:
            right_bboxes = right_bboxes.copy()
            right_bboxes[:, 0] += half_w
            right_bboxes[:, 2] += half_w
        pieces = [b for b in (left_bboxes, right_bboxes) if b.shape[0] > 0]
        bboxes_eq_np = _vstack_bboxes(pieces)
    else:
        bboxes_eq_np = _run_det(img_rgb_chw)

    if recognition_models is None:
        default_rec_model = str(
            control_dict.get("RecognitionModelSelection", "Inswapper128ArcFace")
        )
        rec_models = [default_rec_model]
    else:
        rec_models = [str(m) for m in recognition_models if m]

    lm_score_retry = max(0.05, lm_score * 0.5)

    def _extract_crops_for_bboxes(
        conv: EquirectangularConverter, bboxes_arr: np.ndarray
    ) -> list[dict[str, Any]]:
        crops: list[dict[str, Any]] = []
        for row in bboxes_arr:
            if is_cancelled is not None and is_cancelled():
                return []
            bbox_4 = row[:4].astype(np.float32, copy=True)
            score = float(row[4]) if row.shape[0] >= 5 else 1.0

            theta, phi = conv.calculate_theta_phi_from_bbox(bbox_4)
            cx = (float(bbox_4[0]) + float(bbox_4[2])) / 2.0
            cy = (float(bbox_4[1]) + float(bbox_4[3])) / 2.0
            is_left_eye: bool | None = geometry.eye_of_pixel(cx, cy)

            ang_w_deg, ang_h_deg = geometry.bbox_angular_size_deg(bbox_4, phi)
            dynamic_fov = float(
                np.clip(
                    max(ang_w_deg, ang_h_deg) * VR_FOV_SCALE_FACTOR,
                    15.0,
                    vr_max_fov,
                )
            )
            crop_size = _resolve_crop_resolution(
                control_dict, geometry, dynamic_fov_deg=dynamic_fov
            )

            face_crop = conv.get_perspective_crop(
                dynamic_fov,
                theta,
                phi,
                crop_size,
                crop_size,
                is_left_eye=is_left_eye,
            )
            if face_crop is None or face_crop.numel() == 0:
                continue
            crops.append(
                {
                    "bbox_4": bbox_4,
                    "score": score,
                    "theta": float(theta),
                    "phi": float(phi),
                    "is_left_eye": is_left_eye,
                    "dynamic_fov": float(dynamic_fov),
                    "crop_size": int(crop_size),
                    "face_crop": face_crop,
                }
            )
        return crops

    def _embed_extracted_crops(crops: list[dict[str, Any]]) -> list[VRFaceDetection]:
        out: list[VRFaceDetection] = []
        for idx_item, item in enumerate(crops):
            if is_cancelled is not None and is_cancelled():
                return []
            bbox_4 = item["bbox_4"]
            score = item["score"]
            theta = item["theta"]
            phi = item["phi"]
            is_left_eye = item["is_left_eye"]
            dynamic_fov = item["dynamic_fov"]
            crop_size = item["crop_size"]
            face_crop = item["face_crop"]

            pad = int(crop_size * 0.025)
            fallback_crop_bbox = np.array(
                [pad, pad, crop_size - pad, crop_size - pad], dtype=np.float32
            )
            projected_bbox = project_frame_bbox_to_perspective_crop(
                bbox_4,
                theta,
                phi,
                dynamic_fov,
                crop_size,
                geometry,
                is_left_eye,
            )
            used_projected_bbox = _is_plausible_target_crop_bbox(
                projected_bbox, crop_size
            )
            crop_face_bbox = (
                projected_bbox if used_projected_bbox else fallback_crop_bbox
            )

            neighbor_crop_bboxes: list[np.ndarray] = []
            for other_idx, other_item in enumerate(crops):
                if other_idx == idx_item or other_item["is_left_eye"] != is_left_eye:
                    continue
                nb_proj = project_frame_bbox_to_perspective_crop(
                    other_item["bbox_4"],
                    theta,
                    phi,
                    dynamic_fov,
                    crop_size,
                    geometry,
                    is_left_eye,
                )
                if nb_proj is not None and (
                    not used_projected_bbox
                    or not _is_duplicate_of_target_crop_bbox(nb_proj, crop_face_bbox)
                ):
                    neighbor_crop_bboxes.append(nb_proj)

            lm_kwargs: dict[str, Any] = {"use_mean_eyes": use_mean_eyes}
            if neighbor_crop_bboxes:
                lm_kwargs["neighbor_bboxes"] = neighbor_crop_bboxes

            kps_5_raw, kps_all_raw, _ = runner.run_detect_landmark(
                img=face_crop,
                bbox=crop_face_bbox,
                det_kpss=[],
                detect_mode=lm_mode,
                score=lm_score,
                from_points=False,
                **lm_kwargs,
            )
            if len(kps_5_raw) == 0 or not _is_valid_phase1_kps5(
                kps_5_raw, crop_size, crop_face_bbox, neighbor_crop_bboxes
            ):
                kps_5_raw, kps_all_raw, _ = runner.run_detect_landmark(
                    img=face_crop,
                    bbox=fallback_crop_bbox,
                    det_kpss=[],
                    detect_mode=lm_mode,
                    score=lm_score_retry,
                    from_points=False,
                    use_mean_eyes=use_mean_eyes,
                )
                if len(kps_5_raw) == 0 or not _is_valid_phase1_kps5(
                    kps_5_raw, crop_size, crop_face_bbox, neighbor_crop_bboxes
                ):
                    continue
            if len(kps_5_raw) == 0:
                continue

            kps_5_np = np.asarray(kps_5_raw, dtype=np.float32)
            if kps_5_np.ndim == 3 and kps_5_np.shape[0] > 0:
                kps_5_np = kps_5_np[0]
            if kps_5_np.shape != (5, 2):
                continue

            kps_all_np: np.ndarray | None = None
            if len(kps_all_raw) > 0:
                kps_all_np = np.asarray(kps_all_raw, dtype=np.float32)

            embeddings: dict[str, np.ndarray] = {}
            thumbnail_hwc: torch.Tensor | None = None
            if extract_embeddings:
                try:
                    for rec_model in rec_models:
                        emb, cropped_thumb = runner.run_recognize_direct(
                            face_crop,
                            kps_5_np,
                            similarity_type,
                            rec_model,
                        )
                        if isinstance(emb, np.ndarray) and emb.size > 0:
                            embeddings[rec_model] = emb
                        if thumbnail_hwc is None and isinstance(
                            cropped_thumb, torch.Tensor
                        ):
                            thumbnail_hwc = cropped_thumb
                except FaceAlignmentError:
                    continue

            out.append(
                VRFaceDetection(
                    bbox=bbox_4,
                    kps_5=kps_5_np,
                    cropped_face_rgb_chw=face_crop,
                    embeddings=embeddings,
                    theta=float(theta),
                    phi=float(phi),
                    fov=float(dynamic_fov),
                    is_left_eye=is_left_eye,
                    score=score,
                    kps_all=kps_all_np,
                    cropped_thumbnail_hwc=thumbnail_hwc,
                )
            )
        return out

    def _run_tile_detection(
        conv: EquirectangularConverter, existing_eq_bboxes: np.ndarray
    ) -> np.ndarray:
        tile_crop_size = min(512, _resolve_crop_resolution(control_dict, geometry))
        tile_found: list[np.ndarray] = []
        tile_clipped: list[bool] = []
        for tile_theta, tile_phi in geometry.tile_grid(tile_fov_deg=VR_TILE_FOV_DEG):
            if is_cancelled is not None and is_cancelled():
                return np.empty((0, 4), dtype=np.float32)
            tile_is_left = geometry.eye_of_theta(tile_theta)
            tile_crop = conv.get_perspective_crop(
                VR_TILE_FOV_DEG,
                tile_theta,
                tile_phi,
                tile_crop_size,
                tile_crop_size,
                is_left_eye=tile_is_left,
            )
            if tile_crop is None or tile_crop.numel() == 0:
                continue
            tile_rot_angles = (
                [0, 90, 180, 270]
                if (
                    abs(tile_phi) > 60.0
                    and control_dict.get("AutoRotationToggle", False)
                )
                else [0]
            )
            bboxes_tile = _run_det(tile_crop, rotation_angles=tile_rot_angles)
            for bbox_tile in bboxes_tile:
                eq_bbox = _project_crop_bbox_to_frame(
                    bbox_tile[:4],
                    tile_theta,
                    tile_phi,
                    VR_TILE_FOV_DEG,
                    tile_crop_size,
                    geometry,
                    tile_is_left,
                )
                if eq_bbox is None:
                    continue
                base_score = (
                    float(bbox_tile[4]) if bboxes_tile.shape[1] >= 5 else 0.9
                )
                centrality = _tile_border_centrality_weight(bbox_tile, tile_crop_size)
                tile_found.append(
                    np.append(eq_bbox, base_score * centrality).astype(np.float32)
                )
                tile_clipped.append(centrality < 1.0)

        if not tile_found:
            return np.empty((0, 4), dtype=np.float32)
        tile_arr = _norm_bboxes(np.array(tile_found, dtype=np.float32))
        clipped_arr = np.asarray(tile_clipped, dtype=bool)
        if tile_arr.shape[0] > 1:
            tile_boxes_t = torch.from_numpy(
                tile_arr[:, :4].astype(np.float32, copy=False)
            )
            tile_scores_t = (
                torch.from_numpy(tile_arr[:, 4].astype(np.float32, copy=False)).clamp(
                    min=1e-6
                )
                if tile_arr.shape[1] >= 5
                else (
                    (tile_boxes_t[:, 2] - tile_boxes_t[:, 0])
                    * (tile_boxes_t[:, 3] - tile_boxes_t[:, 1])
                ).clamp(min=0.0)
            )
            keep_nms = torchvision.ops.nms(
                tile_boxes_t, tile_scores_t, iou_threshold=0.35
            ).numpy()
            tile_arr = tile_arr[keep_nms]
            clipped_arr = clipped_arr[keep_nms]
        if tile_arr.shape[0] > 1:
            tile_boxes_t = torch.from_numpy(
                tile_arr[:, :4].astype(np.float32, copy=False)
            )
            cont = _pairwise_containment(tile_boxes_t, tile_boxes_t).numpy()
            scale_ratio = _pairwise_area_ratio(tile_boxes_t, tile_boxes_t).numpy()
            kept_idx: list[int] = []
            for ci in range(tile_arr.shape[0]):
                if any(
                    (clipped_arr[ci] and cont[ci, ki] >= 0.65)
                    or (scale_ratio[ci, ki] >= 0.25 and cont[ci, ki] >= 0.80)
                    for ki in kept_idx
                ):
                    continue
                kept_idx.append(ci)
            tile_arr = tile_arr[kept_idx]
            clipped_arr = clipped_arr[kept_idx]
        if existing_eq_bboxes.shape[0] > 0 and tile_arr.shape[0] > 0:
            tile_boxes_t = torch.from_numpy(
                tile_arr[:, :4].astype(np.float32, copy=False)
            )
            eq_boxes_t = torch.from_numpy(
                existing_eq_bboxes[:, :4].astype(np.float32, copy=False)
            )
            iou_mat = torchvision.ops.box_iou(tile_boxes_t, eq_boxes_t)
            cont_mat = _pairwise_containment(tile_boxes_t, eq_boxes_t)
            scale_mat = _pairwise_area_ratio(tile_boxes_t, eq_boxes_t)
            clipped_t = torch.from_numpy(clipped_arr)[:, None]
            nested_dup = (clipped_t & (cont_mat >= 0.65)) | (
                (scale_mat >= 0.25) & (cont_mat >= 0.80)
            )
            novel_mask = (
                (iou_mat.max(dim=1).values < 0.35) & (~nested_dup.any(dim=1))
            ).numpy()
            return tile_arr[novel_mask]
        return tile_arr

    try:
        converter = EquirectangularConverter(
            img_rgb_chw,
            device=device,
            geometry=geometry,
            copy_tensor=False,
        )
    except TypeError:
        converter = EquirectangularConverter(
            img_rgb_chw,
            device=device,
            geometry=geometry,
        )

    use_tile_detection = bool(control_dict.get("VR180TileDetectionToggle", False))
    extracted_crops: list[dict[str, Any]] = []
    eq_results: list[VRFaceDetection] = []
    novel_tile_crops: list[dict[str, Any]] = []
    early_matched = False
    try:
        if is_cancelled is not None and is_cancelled():
            return []

        if use_tile_detection and skip_tiles_if_all_matched is not None:
            # Phase 4C: Run equirectangular Pass 1 + Pass 2 first; if every target face
            # already matches, skip the expensive 24-tile perspective detection loop.
            bboxes_eq_nms = _run_nms(bboxes_eq_np, device=device, iou_threshold=0.5)
            if bboxes_eq_nms.shape[0] > 0:
                eq_crops = _extract_crops_for_bboxes(converter, bboxes_eq_nms)
                # Release any full-frame float cache before landmark/ArcFace inference
                if (
                    hasattr(converter, "e2p_instance")
                    and converter.e2p_instance is not None
                ):
                    converter.e2p_instance._img_float = None
                if is_cancelled is not None and is_cancelled():
                    return []
                eq_results = _embed_extracted_crops(eq_crops)
                del eq_crops
                if is_cancelled is not None and is_cancelled():
                    return []
                if eq_results and skip_tiles_if_all_matched(eq_results):
                    early_matched = True

            if not early_matched:
                novel_tile = _run_tile_detection(converter, bboxes_eq_nms)
                if is_cancelled is not None and is_cancelled():
                    return []
                if novel_tile.shape[0] > 0:
                    novel_tile = _run_nms(novel_tile, device=device, iou_threshold=0.5)
                    novel_tile_crops = _extract_crops_for_bboxes(converter, novel_tile)
        else:
            # 2. Optional tiled perspective detection (N-M18: cap tile crops to 512px)
            if use_tile_detection:
                novel_tile = _run_tile_detection(converter, bboxes_eq_np)
                if is_cancelled is not None and is_cancelled():
                    return []
                if novel_tile.shape[0] > 0:
                    if bboxes_eq_np.shape[0] > 0:
                        n_cols = max(bboxes_eq_np.shape[1], novel_tile.shape[1])
                        if bboxes_eq_np.shape[1] < n_cols:
                            bboxes_eq_np = np.hstack(
                                [
                                    bboxes_eq_np,
                                    np.full(
                                        (
                                            bboxes_eq_np.shape[0],
                                            n_cols - bboxes_eq_np.shape[1],
                                        ),
                                        0.9,
                                        dtype=np.float32,
                                    ),
                                ]
                            )
                        if novel_tile.shape[1] < n_cols:
                            novel_tile = np.hstack(
                                [
                                    novel_tile,
                                    np.full(
                                        (
                                            novel_tile.shape[0],
                                            n_cols - novel_tile.shape[1],
                                        ),
                                        0.9,
                                        dtype=np.float32,
                                    ),
                                ]
                            )
                        bboxes_eq_np = np.vstack([bboxes_eq_np, novel_tile])
                    else:
                        bboxes_eq_np = novel_tile

            # 3. Post-merge NMS
            bboxes_eq_np = _run_nms(bboxes_eq_np, device=device, iou_threshold=0.5)
            if bboxes_eq_np.shape[0] == 0:
                return []

            # 4a. Pass 1: extract all undistorted perspective crops, then immediately
            # release converter._img_float (~354 MB at 8K) before landmark/ArcFace passes.
            extracted_crops = _extract_crops_for_bboxes(converter, bboxes_eq_np)
    finally:
        if hasattr(converter, "e2p_instance") and converter.e2p_instance is not None:
            converter.e2p_instance._img_float = None
        del converter

    if is_cancelled is not None and is_cancelled():
        return []

    if use_tile_detection and skip_tiles_if_all_matched is not None:
        if early_matched:
            results = eq_results
        else:
            novel_results = (
                _embed_extracted_crops(novel_tile_crops) if novel_tile_crops else []
            )
            results = eq_results + novel_results
    else:
        if not extracted_crops:
            return []
        # 4b. Pass 2: detect landmarks and compute embeddings on extracted crops
        results = _embed_extracted_crops(extracted_crops)

    if deduplicate_stereo:
        results = _deduplicate_stereo_detections(results, geometry)

    return results
