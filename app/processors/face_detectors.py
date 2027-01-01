import copy
import threading
from typing import TYPE_CHECKING, Dict, Any

import torch
from torchvision.transforms import v2
from torchvision.ops import box_iou, nms
import numpy as np
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker

from app.processors.external.yolox.tracker.basetrack import BaseTrack
from app.processors.utils import coreml, faceutil, platform_support

try:
    from app.processors.external.yolox.tracker.byte_tracker import BYTETracker
except ImportError:
    BYTETracker = None  # type: ignore[assignment,misc]

# Canonical 5-point landmark offsets expressed as fractions of a bounding box's
# width/height. Derived from the ArcFace 112×112 destination template
# (left eye, right eye, nose, left mouth, right mouth). Used to synthesise
# landmarks for detectors that output only boxes (e.g. Yolov11 VR180).
_KPS_TEMPLATE_FRACTIONS = np.array(
    [
        [0.34192, 0.46158],  # left eye
        [0.65653, 0.45983],  # right eye
        [0.50022, 0.64051],  # nose tip
        [0.37097, 0.82469],  # left mouth corner
        [0.63152, 0.82325],  # right mouth corner
    ],
    dtype=np.float32,
)


class _BYTETRACK_ARGS:
    """BYTETracker parameters — populated from UI control values when available."""

    def __init__(self, control: dict | None = None):
        """Initialises BYTETracker parameters from the given UI control dict."""
        c = control or {}
        self.track_thresh = c.get("ByteTrackTrackThreshSlider", 40) / 100.0
        self.match_thresh = c.get("ByteTrackMatchThreshSlider", 80) / 100.0
        self.track_buffer = int(c.get("ByteTrackTrackBufferSlider", 30))
        self.mot20 = False


class FaceDetectors:
    """
    Manages and executes various face detection models.
    This class acts as a dispatcher to select the appropriate detector and provides
    helper methods for image preparation and filtering of detection results.
    """

    def unload_models(self):
        """
        Unloads all currently loaded face detector models from memory.
        """
        with self._ort_model_lock:
            loaded_models = getattr(self, "_loaded_detector_models", None)
            models_to_unload = (
                set(loaded_models) if loaded_models is not None else set()
            )
            if self.current_detector_model:
                models_to_unload.add(self.current_detector_model)
            if loaded_models is not None:
                loaded_models.clear()
            self.current_detector_model = None
        for model_name in models_to_unload:
            self.models_processor.unload_model(model_name)

    LARGE_FACE_PAD_FRAC: float = 0.25

    @staticmethod
    def _pad_image_for_detection(
        img: torch.Tensor, pad_frac: float
    ) -> tuple[torch.Tensor, int, int]:
        """Pad a CHW image symmetrically with edge-replicate padding.

        RetinaFace and SCRFD2.5g have a fixed stride-32 maximum anchor receptive
        field; tightly framed 512x512/112x112 face crops and close-up portraits
        exceed that scale (especially at 640px input size) and drop below
        threshold. Adding ~25% replicate border padding keeps large faces inside
        the optimal anchor range across detectors without altering input size.
        """
        if pad_frac <= 0.0 or not isinstance(img, torch.Tensor) or img.ndim != 3:
            return img, 0, 0
        h, w = int(img.shape[1]), int(img.shape[2])
        if h < 2 or w < 2:
            return img, 0, 0
        pad_x = max(1, round(w * float(pad_frac)))
        pad_y = max(1, round(h * float(pad_frac)))
        padded = torch.nn.functional.pad(
            img.unsqueeze(0),
            (pad_x, pad_x, pad_y, pad_y),
            mode="replicate",
        ).squeeze(0)
        return padded, pad_x, pad_y

    @staticmethod
    def _unpad_detection_outputs(
        det: np.ndarray,
        kpss_5: np.ndarray,
        kpss: np.ndarray,
        pad_x: int,
        pad_y: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Shift detected boxes and keypoints back into unpadded image coordinates."""
        if pad_x == 0 and pad_y == 0:
            return det, kpss_5, kpss
        px = float(pad_x)
        py = float(pad_y)
        if det is not None and len(det) > 0:
            det = np.asarray(det, dtype=np.float32).copy()
            det[:, [0, 2]] -= px
            det[:, [1, 3]] -= py
        if kpss_5 is not None and len(kpss_5) > 0:
            kpss_5 = np.asarray(kpss_5, dtype=np.float32).copy()
            kpss_5[:, :, 0] -= px
            kpss_5[:, :, 1] -= py
        if kpss is not None and len(kpss) > 0:
            if (
                isinstance(kpss, np.ndarray)
                and kpss.dtype != object
                and kpss.ndim == 3
                and kpss.shape[-1] >= 2
            ):
                kpss = kpss.astype(np.float32, copy=True)
                kpss[:, :, 0] -= px
                kpss[:, :, 1] -= py
            else:
                shifted_kpss: list[np.ndarray] = []
                for kp in kpss:
                    kp_arr = np.asarray(kp, dtype=np.float32).copy()
                    if kp_arr.ndim >= 2 and kp_arr.shape[-1] >= 2:
                        kp_arr[..., 0] -= px
                        kp_arr[..., 1] -= py
                    shifted_kpss.append(kp_arr)
                if isinstance(kpss, np.ndarray) and kpss.dtype == object:
                    kpss_obj = np.empty(len(shifted_kpss), dtype=object)
                    for idx, kp_arr in enumerate(shifted_kpss):
                        kpss_obj[idx] = kp_arr
                    kpss = kpss_obj
                else:
                    kpss = np.asarray(shifted_kpss, dtype=np.float32)
        return det, kpss_5, kpss

    @staticmethod
    def _should_retry_with_padding(
        img: torch.Tensor, detect_mode: str, input_size: tuple[int, int] | int
    ) -> bool:
        """Return True when a close-up face could exceed SCRFD/RetinaFace's stride-32 ceiling.

        16:9 landscape frames resize to new_h <= 360 even at 640x640, so empty
        landscape frames never incur an unnecessary retry pass. Square, 4:3,
        portrait, and 9:16 frames resize to new_h >= 400 and benefit from a
        25%-per-side replicate-padded retry when the unpadded pass misses a large face.
        """
        if (
            detect_mode not in ("RetinaFace", "SCRFD")
            or not isinstance(img, torch.Tensor)
            or img.ndim != 3
        ):
            return False
        in_w, in_h = (
            input_size
            if isinstance(input_size, tuple)
            else (int(input_size), int(input_size))
        )
        img_h, img_w = int(img.shape[1]), int(img.shape[2])
        if img_h <= 0 or img_w <= 0 or in_w <= 0 or in_h <= 0:
            return False
        im_ratio = img_h / float(img_w)
        model_ratio = in_h / float(in_w)
        new_h = in_h if im_ratio >= model_ratio else round(in_w * im_ratio)
        return new_h >= 400

    @staticmethod
    def _unrotate_bboxes(bboxes: np.ndarray, im_matrix: np.ndarray) -> np.ndarray:
        """Transform all 4 bbox corners by inverse affine ``im_matrix`` (handles any rotation angle)."""
        if bboxes is None or len(bboxes) == 0:
            return bboxes
        b = np.asarray(bboxes, dtype=np.float32)
        c1 = faceutil.trans_points2d(b[:, [0, 1]], im_matrix)
        c2 = faceutil.trans_points2d(b[:, [2, 1]], im_matrix)
        c3 = faceutil.trans_points2d(b[:, [2, 3]], im_matrix)
        c4 = faceutil.trans_points2d(b[:, [0, 3]], im_matrix)
        xs = np.stack((c1[:, 0], c2[:, 0], c3[:, 0], c4[:, 0]), axis=1)
        ys = np.stack((c1[:, 1], c2[:, 1], c3[:, 1], c4[:, 1]), axis=1)
        return np.stack(
            (xs.min(axis=1), ys.min(axis=1), xs.max(axis=1), ys.max(axis=1)), axis=1
        ).astype(b.dtype, copy=False)

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ):
        """
        Initialises the FaceDetectors instance.

        Args:
            models_processor: The parent ModelsProcessor that owns this helper.
                              Provides access to model sessions, device, and signals.
            function_worker: The central FunctionWorker instance. Passed to sub-processors
                              so they can route calls through this Facade.
        """
        self.models_processor = models_processor
        self.function_worker = function_worker
        self.center_cache: Dict[tuple, np.ndarray] = {}
        self._center_cache_lock = threading.Lock()
        self.current_detector_model = None
        self._loaded_detector_models: set[str] = set()
        self._ort_model_lock = (
            threading.Lock()
        )  # serialises ONNX model switch (unload→load)

        # Tracking State
        self.tracker: Any = None
        self.track_history: dict = {}  # {track_id: {'cum_score': float, 'last_seen': int}}
        self._track_history_lock = threading.Lock()
        # BT-06/BT-07: dedicated lock for BYTETracker instance and frame_id to prevent
        # concurrent workers from corrupting Kalman filter state
        self._tracker_lock = threading.Lock()
        self._tracker_frame_seq: int = 0
        self._low_match_streak: int = 0
        self._scene_cut_baseline_ids: set[int] = set()
        self._last_track_ids_lock = threading.Lock()
        self.last_track_ids: list[int | None] = []
        self.lambda_s = 0.3  # Smoothing factor for cumulative scores

        # This map links a detector name (from the UI) to its model file and processing function.
        self.detector_map: Dict[str, Dict[str, Any]] = {
            "RetinaFace": {
                "model_name": "RetinaFace",
                "function": self.detect_retinaface,
            },
            "SCRFD": {"model_name": "SCRFD2.5g", "function": self.detect_scrdf},
            "Yolov8": {"model_name": "YoloFace8n", "function": self.detect_yoloface},
            "Yunet": {"model_name": "YunetN", "function": self.detect_yunet},
            "Yolov11 VR180": {
                "model_name": "YoloFace11nVR180",
                "function": self.detect_yoloface11_vr180,
            },
            "Yolov12 VR180": {
                "model_name": "YoloFace12nVR180",
                "function": self.detect_yoloface12_vr180,
            },
        }

    def _prepare_detection_image(
        self, img: torch.Tensor, input_size: tuple, normalization_mode: str
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """
        OPTIMIZED: Prepares an image for a face detection model by resizing and padding.
        Replaced explicit canvas creation, slicing, and permutations with native PyTorch padding
        to eliminate memory fragmentation and speed up VRAM operations.
        """
        if not isinstance(input_size, tuple):
            input_size = (input_size, input_size)

        # Calculate new dimensions to resize the image while maintaining aspect ratio.
        img_height, img_width = img.shape[1], img.shape[2]
        im_ratio = img_height / img_width
        model_ratio = input_size[1] / input_size[0]

        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = max(1, min(input_size[0], int(round(new_height / im_ratio))))
        else:
            new_width = input_size[0]
            new_height = max(1, min(input_size[1], int(round(new_width * im_ratio))))

        # Store independent [scale_x, scale_y] on CPU (only consumed on host during post-scaling)
        det_scale = torch.tensor(
            [new_width / float(img_width), new_height / float(img_height)],
            dtype=torch.float32,
        )

        if new_height == img_height and new_width == img_width:
            resized_img = img
        else:
            resized_img = v2.functional.resize(
                img,
                [new_height, new_width],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )

        # --- OPTIMIZATION: Native Zero-Copy Padding ---
        # Calculate needed padding on the right and bottom
        pad_right = input_size[0] - new_width
        pad_bottom = input_size[1] - new_height

        # Determine target dtype
        canvas_dtype = (
            torch.float32
            if normalization_mode in ["retinaface", "scrfd"]
            else torch.uint8
        )

        # Cast BEFORE padding to avoid casting the newly padded pixels (saves VRAM bandwidth)
        if canvas_dtype == torch.uint8 and resized_img.dtype != torch.uint8:
            # Assuming resized_img might be float [0, 255] after resize
            resized_img_casted = resized_img.clamp(0, 255).byte()
        elif canvas_dtype == torch.float32 and resized_img.dtype == torch.uint8:
            resized_img_casted = resized_img.float()
        else:
            resized_img_casted = resized_img

        # Native PyTorch Pad: applies (left, right, top, bottom) to the last 2 dimensions (H, W)
        det_img = torch.nn.functional.pad(
            resized_img_casted, (0, pad_right, 0, pad_bottom), mode="constant", value=0
        )

        # Apply model-specific color space.
        if normalization_mode == "yunet":
            # RGB to BGR natively without permutations
            det_img = det_img[[2, 1, 0], :, :]

        # Apply normalization ONLY for RetinaFace/SCRFD here.
        if normalization_mode in ["retinaface", "scrfd"]:
            det_img = (det_img - 127.5) / 128.0  # Normalize to [-1.0, 1.0] range

        return det_img, det_scale, input_size

    @staticmethod
    def apply_keypoint_aware_nms(
        boxes: torch.Tensor,
        scores: torch.Tensor,
        kpss: torch.Tensor | None,
        base_iou_threshold: float = 0.40,
        hard_duplicate_iou: float = 0.70,
        min_kps_separation_ratio: float = 0.30,
    ) -> torch.Tensor:
        """Suppress duplicate face detections while preserving closely embracing faces.

        Standard box-only NMS at IoU 0.40 deletes one person whenever two faces
        overlap during an embrace, kiss, or dance. Here:
        - Pairs with IoU >= ``hard_duplicate_iou`` (0.70) are always suppressed.
        - Pairs with ``base_iou_threshold <= IoU < hard_duplicate_iou`` are kept
          when both detections have valid 5-point keypoints whose centroids are
          clearly separated (distance >= ``min_kps_separation_ratio * min_side``).
        """
        num_boxes = int(boxes.shape[0])
        if num_boxes <= 1:
            return torch.arange(num_boxes, device=boxes.device, dtype=torch.long)

        # Collapse redundant raw anchors of the same face first using native NMS
        # across ALL candidates (no pre-NMS truncation) so a high-anchor-count
        # face can never crowd out other faces in the frame.
        pre_keep = nms(boxes, scores, iou_threshold=hard_duplicate_iou)
        if pre_keep.numel() > 512:
            pre_keep = pre_keep[:512]
        if pre_keep.numel() <= 1:
            return pre_keep

        order = pre_keep

        sorted_boxes = boxes[order]
        iou_matrix = box_iou(sorted_boxes, sorted_boxes)

        has_kps = (
            kpss is not None
            and kpss.ndim == 3
            and kpss.shape[0] == num_boxes
            and kpss.shape[1] >= 5
        )
        if has_kps and kpss is not None:
            sorted_kps = kpss[order]
            kps_centroids = sorted_kps.mean(dim=1)  # (N, 2)
            kps_span = (sorted_kps.amax(dim=1) - sorted_kps.amin(dim=1)).amax(dim=1)
            kps_valid = torch.isfinite(kps_centroids).all(dim=1) & (kps_span > 1.0)
            box_sides = torch.minimum(
                (sorted_boxes[:, 2] - sorted_boxes[:, 0]).clamp(min=1.0),
                (sorted_boxes[:, 3] - sorted_boxes[:, 1]).clamp(min=1.0),
            )
        else:
            kps_centroids = None
            kps_valid = None
            box_sides = None

        suppressed = torch.zeros(
            sorted_boxes.shape[0], dtype=torch.bool, device=boxes.device
        )
        keep_positions: list[int] = []

        for idx in range(sorted_boxes.shape[0]):
            if suppressed[idx]:
                continue
            keep_positions.append(idx)
            if idx + 1 >= sorted_boxes.shape[0]:
                break

            rest_ious = iou_matrix[idx, idx + 1 :]
            hard_dup = rest_ious >= hard_duplicate_iou
            soft_overlap = (rest_ious >= base_iou_threshold) & (~hard_dup)

            if soft_overlap.any():
                if (
                    kps_centroids is not None
                    and kps_valid is not None
                    and box_sides is not None
                    and bool(kps_valid[idx].item())
                ):
                    rest_valid = kps_valid[idx + 1 :]
                    centroid_dist = torch.linalg.norm(
                        kps_centroids[idx + 1 :] - kps_centroids[idx], dim=1
                    )
                    min_pair_side = torch.minimum(box_sides[idx], box_sides[idx + 1 :])
                    # Suppress if keypoints are missing OR centroids are too close (same face)
                    same_face_kps = (~rest_valid) | (
                        centroid_dist < (min_kps_separation_ratio * min_pair_side)
                    )
                    soft_dup = soft_overlap & same_face_kps
                else:
                    soft_dup = soft_overlap
                suppressed[idx + 1 :] |= hard_dup | soft_dup
            else:
                suppressed[idx + 1 :] |= hard_dup

        keep_local = torch.tensor(keep_positions, dtype=torch.long, device=boxes.device)
        return order[keep_local]

    def _filter_detections_gpu(
        self,
        scores_list,
        bboxes_list,
        kpss_list,
        img_height,
        img_width,
        det_scale,
        max_num,
        skip_nms=False,
        has_rotations: bool = False,
        use_keypoint_nms: bool = True,
    ):
        """
        Performs GPU-accelerated NMS, automatic heuristic sorting, and filtering on raw detections.
        Designed for fully automated pipelines: filters out bad rotation artifacts via geometric
        sanity checks and elects the best candidates using a non-linear Confidence/Area heuristic.

        Args:
            scores_list (list): List of score arrays (np.ndarray) from each detection angle.
            bboxes_list (list): List of bounding box arrays (np.ndarray) from each detection angle.
            kpss_list (list): List of keypoint arrays (np.ndarray) from each detection angle.
            img_height (int): The *original* height of the source image.
            img_width (int): The *original* width of the source image.
            det_scale (torch.Tensor): The scaling factor used to resize the image.
            max_num (int): The maximum number of faces to return.
            skip_nms (bool): If True, skips the Non-Maximum Suppression step.

        Returns:
            tuple: (det, kpss_final, score_values)
        """
        if not bboxes_list:
            return None, None, None

        # ----------------------------------------------------------------------
        # 1. TENSOR CREATION & THREAD SAFETY
        # ----------------------------------------------------------------------
        # Keep small candidate sets (N <= 512) on CPU tensors to eliminate 3 H2D
        # uploads + 5 blocking D2H CUDA syncs per frame while running exact
        # torchvision.ops.nms.
        bboxes_np = np.vstack(bboxes_list)
        if bboxes_np.size == 0:
            return None, None, None

        scores_np = np.vstack(scores_list)
        kpss_np = np.vstack(kpss_list)
        target_device = (
            "cpu" if bboxes_np.shape[0] <= 512 else self.models_processor.device
        )

        scores_tensor = torch.tensor(
            scores_np, dtype=torch.float32, device=target_device
        ).squeeze()
        bboxes_tensor = torch.tensor(
            bboxes_np, dtype=torch.float32, device=target_device
        )
        kpss_tensor = torch.tensor(kpss_np, dtype=torch.float32, device=target_device)

        if bboxes_tensor.numel() == 0:
            return None, None, None
        if bboxes_tensor.dim() == 1 and bboxes_tensor.numel() == 4:
            bboxes_tensor = bboxes_tensor.unsqueeze(0)
        if scores_tensor.dim() == 0:
            scores_tensor = scores_tensor.unsqueeze(0)
        if bboxes_tensor.size(0) != scores_tensor.size(0):
            return None, None, None

        bboxes_tensor = bboxes_tensor.contiguous()
        scores_tensor = scores_tensor.contiguous()

        # ----------------------------------------------------------------------
        # 2. KEYPOINT-AWARE NON-MAXIMUM SUPPRESSION (NMS)
        # ----------------------------------------------------------------------
        if not skip_nms:
            if use_keypoint_nms:
                # Keeps distinct overlapping/embracing faces whose 5-point landmarks
                # are well separated, while suppressing true duplicate boxes.
                keep_indices = self.apply_keypoint_aware_nms(
                    bboxes_tensor,
                    scores_tensor,
                    kpss_tensor,
                    base_iou_threshold=0.40,
                    hard_duplicate_iou=0.70,
                    min_kps_separation_ratio=0.30,
                )
            else:
                # Box-only detectors (e.g. VR180 YOLO) synthesize upright keypoints
                # per rotation angle; standard box NMS cleanly deduplicates across
                # multi-angle passes without synthetic keypoint disagreement.
                keep_indices = nms(bboxes_tensor, scores_tensor, iou_threshold=0.40)
            det_boxes = bboxes_tensor[keep_indices]
            det_kpss = kpss_tensor[keep_indices]
            det_scores = scores_tensor[keep_indices]
        else:
            det_boxes = bboxes_tensor
            det_kpss = kpss_tensor
            det_scores = scores_tensor

        # ----------------------------------------------------------------------
        # 3. GEOMETRIC SANITY CHECK (Pose-Tolerant KPS Boundary Validation)
        # ----------------------------------------------------------------------
        # Use one uniform, pose-tolerant sanity rule for both rotated and upright
        # passes so side-profile faces are never dropped asymmetrically just
        # because another frontal face is present in the frame.
        if det_boxes.shape[0] > 0:
            box_widths = (det_boxes[:, 2] - det_boxes[:, 0]).clamp(min=1.0)
            box_heights = (det_boxes[:, 3] - det_boxes[:, 1]).clamp(min=1.0)

            margin_x = torch.clamp(box_widths * 0.40, min=10.0)
            margin_y = torch.clamp(box_heights * 0.40, min=10.0)

            min_x = det_boxes[:, 0] - margin_x
            min_y = det_boxes[:, 1] - margin_y
            max_x = det_boxes[:, 2] + margin_x
            max_y = det_boxes[:, 3] + margin_y

            in_bounds = (
                (det_kpss[:, :, 0] >= min_x.unsqueeze(1))
                & (det_kpss[:, :, 0] <= max_x.unsqueeze(1))
                & (det_kpss[:, :, 1] >= min_y.unsqueeze(1))
                & (det_kpss[:, :, 1] <= max_y.unsqueeze(1))
            )
            # Require at least 2 of 5 keypoints inside the generously padded bbox
            # to reject completely corrupted predictions without dropping profiles.
            valid_kps_mask = in_bounds.sum(dim=1) >= 2
            det_boxes = det_boxes[valid_kps_mask]
            det_kpss = det_kpss[valid_kps_mask]
            det_scores = det_scores[valid_kps_mask]
            if det_boxes.shape[0] == 0:
                return None, None, None

        # ----------------------------------------------------------------------
        # 4. AUTOMATIC NON-LINEAR SORTING HEURISTIC
        # ----------------------------------------------------------------------
        if max_num > 0 and det_boxes.shape[0] > max_num:
            if det_boxes.shape[0] > 1:
                areas = (det_boxes[:, 2] - det_boxes[:, 0]) * (
                    det_boxes[:, 3] - det_boxes[:, 1]
                )
                areas = areas.clamp(min=1.0)

                # Normalize values to prevent scale dominance
                norm_scores = det_scores / (det_scores.max() + 1e-6)
                norm_areas = areas / (areas.max() + 1e-6)

                # Non-linear heuristic. Squaring the confidence drastically punishes
                # uncertain faces. Only highly confident faces can leverage their 'Area'
                # to win the sorting battle. This removes the need for manual UI strategies.
                combined_values = (norm_scores**2) * 0.8 + (norm_areas * 0.2)

                bindex = torch.argsort(combined_values, descending=True)[:max_num]

                det_boxes = det_boxes[bindex]
                det_kpss = det_kpss[bindex]
                det_scores = det_scores[bindex]
            else:
                det_boxes = det_boxes[:max_num]
                det_kpss = det_kpss[:max_num]
                det_scores = det_scores[:max_num]
        else:
            # Standard confidence sort if below max_num
            sorted_indices = torch.argsort(det_scores, descending=True)
            det_boxes = det_boxes[sorted_indices]
            det_kpss = det_kpss[sorted_indices]
            det_scores = det_scores[sorted_indices]

        # ----------------------------------------------------------------------
        # 5. CPU TRANSFER & FINAL SCALING
        # ----------------------------------------------------------------------
        if isinstance(det_scale, torch.Tensor):
            if det_scale.numel() == 2:
                vals = platform_support.copy_to_cpu(det_scale).tolist()
                scale_x, scale_y = float(vals[0]), float(vals[1])
            else:
                scale_x = scale_y = float(platform_support.copy_to_cpu(det_scale).item())
        elif isinstance(det_scale, (tuple, list)) and len(det_scale) == 2:
            scale_x, scale_y = float(det_scale[0]), float(det_scale[1])
        else:
            scale_x = scale_y = float(det_scale)

        det_cpu, kpss_cpu, scores_cpu = platform_support.copy_many_to_cpu(
            det_boxes, det_kpss, det_scores
        )
        det = det_cpu.numpy()
        det[:, [0, 2]] /= scale_x
        det[:, [1, 3]] /= scale_y
        kpss_final = kpss_cpu.numpy()
        kpss_final[:, :, 0] /= scale_x
        kpss_final[:, :, 1] /= scale_y
        score_values = scores_cpu.numpy()

        return det, kpss_final, score_values

    GLR729_MIN_MEAN_SCORE = 0.30

    @staticmethod
    def should_replace_kps5(
        landmark_detect_mode: str,
        landmark_scores: Any,
        det_score: Any = None,
        *,
        refined_kps5: np.ndarray | None = None,
        face_bbox: np.ndarray | None = None,
        original_kps5: np.ndarray | None = None,
        all_face_bboxes: Any = None,
        face_index: int = -1,
        min_landmark_score: float = 0.25,
    ) -> bool:
        """Spatial & confidence gate deciding whether refined 5-pt landmarks replace detector kps_5.

        Never compares incompatible heatmap peak scores directly against detector
        confidence scores. Instead validates geometry (within own bbox, bounded
        drift, not hijacked onto a neighbor bbox) plus a low confidence floor.
        """
        effective_scores = (
            None
            if landmark_detect_mode in ("478", "orformer98", "hrffa")
            else landmark_scores
        )
        if landmark_detect_mode == "glr729":
            # Fixed floor instead of the slider: side views and hidden faces stay well
            # above it. Below, GLR has lost the face (small, heavily compressed videos)
            # and the detector's own points are better.
            min_landmark_score = FaceDetectors.GLR729_MIN_MEAN_SCORE
        if refined_kps5 is not None:
            return faceutil.validate_refined_kps5(
                refined_kps5,
                face_bbox=face_bbox,
                original_kps5=original_kps5,
                all_face_bboxes=all_face_bboxes,
                face_index=face_index,
                landmark_scores=effective_scores,
                min_landmark_score=min_landmark_score,
            )
        if effective_scores is None or len(effective_scores) == 0:
            return True
        scores_arr = np.asarray(effective_scores, dtype=np.float32).reshape(-1)
        valid_scores = scores_arr[np.isfinite(scores_arr)]
        if valid_scores.size == 0:
            return True
        return float(np.mean(valid_scores)) >= float(min_landmark_score)

    def _refine_landmarks(
        self,
        img_landmark: torch.Tensor | None,
        det: np.ndarray,
        kpss: np.ndarray,
        score_values: np.ndarray,
        use_landmark_detection: bool,
        landmark_detect_mode: str,
        landmark_score: float,
        from_points: bool,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Optionally runs a secondary, more detailed landmark detector on the detected faces
        to refine the keypoints. Strictly typed to protect the FunctionWorker boundary.
        """
        kpss_5 = kpss.copy()
        if use_landmark_detection and img_landmark is not None and len(kpss_5) > 0:
            from app.processors.face_landmark_detectors import (
                assign_head_bboxes_to_faces,
            )

            # Filter kwargs already passed positionally to run_detect_landmark
            landmark_kwargs = kwargs.copy()
            for key in ["img", "score", "from_points", "neighbor_bboxes"]:
                landmark_kwargs.pop(key, None)

            assigned_heads: list[np.ndarray | None] | None = None
            if landmark_detect_mode == "hrffa":
                frame_heads = landmark_kwargs.get("head_bboxes")
                if frame_heads is None and hasattr(
                    self.function_worker, "run_detect_head_bboxes"
                ):
                    frame_heads = self.function_worker.run_detect_head_bboxes(
                        img_landmark
                    )
                if frame_heads is not None and len(frame_heads) > 0:
                    assigned_heads = assign_head_bboxes_to_faces(frame_heads, det)

            min_lm_score = max(0.20, float(landmark_score) * 0.5)
            refined_kpss: list[np.ndarray] = []
            for i in range(kpss_5.shape[0]):
                face_kwargs = landmark_kwargs.copy()
                if len(det) > 1:
                    face_kwargs["neighbor_bboxes"] = [
                        det[j] for j in range(len(det)) if j != i
                    ]
                if assigned_heads is not None:
                    head_box_i = assigned_heads[i]
                    face_kwargs["head_bboxes"] = (
                        np.asarray([head_box_i], dtype=np.float32)
                        if head_box_i is not None
                        else np.empty((0, 4), dtype=np.float32)
                    )
                landmark_kpss_5, landmark_kpss, landmark_scores = (
                    self.function_worker.run_detect_landmark(
                        img_landmark,
                        det[i],
                        kpss_5[i],
                        landmark_detect_mode,
                        landmark_score,
                        from_points,
                        **face_kwargs,
                    )
                )
                refined_kpss.append(
                    landmark_kpss if len(landmark_kpss) > 0 else kpss_5[i]
                )
                if len(landmark_kpss_5) > 0:
                    if self.should_replace_kps5(
                        landmark_detect_mode,
                        landmark_scores,
                        score_values[i] if i < len(score_values) else None,
                        refined_kps5=landmark_kpss_5,
                        face_bbox=det[i],
                        original_kps5=kpss_5[i],
                        all_face_bboxes=det,
                        face_index=i,
                        min_landmark_score=min_lm_score,
                    ):
                        kpss_5[i] = landmark_kpss_5
            kpss = np.array(refined_kpss, dtype=object)
        return det, kpss_5, kpss, score_values

    def _run_model_with_lazy_build_check(
        self, model_name: str, ort_session, io_binding
    ) -> list:
        """
        Runs the ONNX session with IOBinding, handling TensorRT lazy build dialogs.
        This centralizes the try/finally logic for showing/hiding the build progress dialog
        and includes the critical CUDA synchronization steps (Pre and Post inference).

        Args:
            model_name (str): The name of the model being run.
            ort_session: The ONNX Runtime session instance.
            io_binding: The pre-configured IOBinding object.

        Returns:
            list: The network outputs from copy_outputs_to_cpu().
        """
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            try:
                self.function_worker.run_ort_with_iobinding(
                    ort_session, io_binding, sync_outputs=True
                )
            except TypeError:
                self.function_worker.run_ort_with_iobinding(ort_session, io_binding)

            net_outs = io_binding.copy_outputs_to_cpu()
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

        return net_outs

    @torch.no_grad()
    def run_detect(
        self,
        img: torch.Tensor,
        detect_mode: str = "RetinaFace",
        max_num: int = 1,
        score: float = 0.5,
        input_size: tuple[int, int] = (512, 512),
        use_landmark_detection: bool = False,
        landmark_detect_mode: str = "203",
        landmark_score: float = 0.5,
        from_points: bool = False,
        rotation_angles: list[int] | None = None,
        bypass_bytetrack: bool = False,
        control_override: dict | None = None,
        return_scores: bool = False,
        return_track_ids: bool = False,
        pad_frac: float = 0.0,
        large_face_pad_fallback: bool = True,
        raw_only: bool = False,
        raw_detections: tuple | None = None,
        **kwargs: Any,
    ) -> tuple:
        """
        Main dispatcher for running face detection. Selects and runs the appropriate model.
        Supports tracking via 'previous_detections'. Strictly typed to ensure inputs are pre-loaded
        to the correct device tensor before inference routing.

        ``raw_only`` stops after the model and returns what it found; that result can be
        given back later as ``raw_detections``, to do the rest without the model.
        """
        rotation_angles = rotation_angles or [0]

        control = (
            control_override
            if isinstance(control_override, dict)
            else self.models_processor.main_window.control
        )
        use_bytetrack = control.get("FaceTrackingEnableToggle", False)
        # bypass_bytetrack=True disables ByteTrack for this call only (e.g. per-eye VR
        # detection where the half-width coordinate space would corrupt tracker state)
        if bypass_bytetrack:
            use_bytetrack = False

        def _pack_return(
            d_out: Any,
            k5_out: Any,
            ka_out: Any,
            sc_out: Any,
            tids_out: list[int | None],
        ) -> tuple:
            if return_scores and return_track_ids:
                return d_out, k5_out, ka_out, sc_out, tids_out
            if return_scores:
                return d_out, k5_out, ka_out, sc_out
            if return_track_ids:
                return d_out, k5_out, ka_out, tids_out
            return d_out, k5_out, ka_out

        # FULL DETECTION FALLBACK
        detector = self.detector_map.get(detect_mode)
        if not detector:
            return _pack_return(
                np.empty((0, 4)),
                np.empty((0, 5, 2)),
                np.empty((0,), dtype=object),
                np.empty((0,), dtype=np.float32),
                [],
            )

        model_name = detector["model_name"]
        # FD-RACE-01: serialise model switch without holding _ort_model_lock across
        # unload_model() (which acquires mp.model_lock -> prevents AB-BA deadlock).
        # Keep a VR180 bbox-only detector and RetinaFace co-resident across repeated
        # VR frames (since VR perspective crops / Reference restorers need RetinaFace
        # alongside the bbox-only detector), while cleanly evicting both on a switch
        # to any other detector or on unload_models().
        _vr_bbox_only_models = ("YoloFace11nVR180", "YoloFace12nVR180")
        with self._ort_model_lock:
            loaded_models = getattr(self, "_loaded_detector_models", None)
            if loaded_models is None:
                loaded_models = set()
                self._loaded_detector_models = loaded_models
            prev_detector_model = self.current_detector_model
            keep_resident_vr = (
                bypass_bytetrack
                and prev_detector_model in _vr_bbox_only_models
                and model_name == "RetinaFace"
            )
            keep_retinaface_for_vr = model_name in _vr_bbox_only_models and (
                "RetinaFace" in loaded_models or prev_detector_model == "RetinaFace"
            )
            models_to_keep = {model_name}
            if keep_resident_vr and prev_detector_model:
                models_to_keep.add(prev_detector_model)
            if keep_retinaface_for_vr:
                models_to_keep.add("RetinaFace")
            stale_models = set(loaded_models) - models_to_keep
            if prev_detector_model and prev_detector_model not in models_to_keep:
                stale_models.add(prev_detector_model)
            loaded_models.difference_update(stale_models)
            loaded_models.update(models_to_keep)
            if not keep_resident_vr:
                self.current_detector_model = model_name
        for stale_model in stale_models:
            self.models_processor.unload_model(stale_model)
        ort_session = self.models_processor.load_model(model_name)
        if not ort_session:
            with self._ort_model_lock:
                self._loaded_detector_models.discard(model_name)
                if self.current_detector_model == model_name:
                    self.current_detector_model = None
            print(
                f"[ERROR] {model_name} model failed to load or is not available. Skipping detection."
            )
            return _pack_return(
                np.empty((0, 4)),
                np.empty((0, 5, 2)),
                np.empty((0,), dtype=object),
                np.empty((0,), dtype=np.float32),
                [],
            )

        detection_function = detector["function"]

        # BT-05: when ByteTrack is enabled use a recall-optimised threshold that
        # respects the user's DetectorScoreSlider (capped at 0.5 so low-confidence
        # detections still reach the tracker's second-association pass).
        # Previously this was always hardcoded to 0.3, ignoring user intent and
        # falling below ByteTracker's own track_thresh (0.4), causing excess FP tracks.
        if use_bytetrack:
            user_score = float(control.get("DetectorScoreSlider", 50)) / 100.0
            effective_score = min(user_score, 0.5)
        else:
            effective_score = float(score)

        args = {
            "img": img,
            "max_num": max_num,
            "score": effective_score,
            # Landmark refinement runs strictly once after ByteTrack/NMS at the end of run_detect
            "use_landmark_detection": False,
            "landmark_detect_mode": landmark_detect_mode,
            "landmark_score": landmark_score,
            "from_points": from_points,
            "rotation_angles": rotation_angles,
            "ort_session": ort_session,
        }
        args.update(kwargs)

        effective_input_size = input_size
        if detect_mode in ["RetinaFace", "SCRFD"]:
            if getattr(self.models_processor, "provider_name", None) == "CoreML":
                # Graphs prepared for CoreML accept one static size only: there is
                # one for each DetectorInputSizeSelection, but the VR face editor
                # may ask for a different size.
                args["ort_session"] = ort_session = coreml.for_input_size(
                    self.models_processor, model_name, ort_session, input_size
                )
                height, width = ort_session.get_inputs()[0].shape[2:4]
                if isinstance(height, int) and isinstance(width, int):
                    effective_input_size = (width, height)
            args["input_size"] = (
                effective_input_size  # Reverted back because some faces are not detected with the auto-resolved size.
            )

        # Run the detector — returns (det, kpss_5, kpss, det_scores)
        if raw_detections is not None:
            det, kpss_5, kpss, det_scores = raw_detections
        elif pad_frac > 0.0:
            padded_img, pad_x, pad_y = self._pad_image_for_detection(
                img, float(pad_frac)
            )
            args["img"] = padded_img
            det, kpss_5, kpss, det_scores = detection_function(**args)
            det, kpss_5, kpss = self._unpad_detection_outputs(
                det, kpss_5, kpss, pad_x, pad_y
            )
        else:
            det, kpss_5, kpss, det_scores = detection_function(**args)
            if (
                large_face_pad_fallback
                and len(det) == 0
                and self._should_retry_with_padding(
                    img, detect_mode, effective_input_size
                )
            ):
                padded_img, pad_x, pad_y = self._pad_image_for_detection(
                    img, self.LARGE_FACE_PAD_FRAC
                )
                if pad_x > 0 or pad_y > 0:
                    retry_args = dict(args)
                    retry_args["img"] = padded_img
                    det, kpss_5, kpss, det_scores = detection_function(**retry_args)
                    det, kpss_5, kpss = self._unpad_detection_outputs(
                        det, kpss_5, kpss, pad_x, pad_y
                    )

        if raw_only:
            return det, kpss_5, kpss, det_scores

        # BT-02: guarantee det_scores is always a 1-D array so downstream boolean
        # indexing and math operations behave consistently (some detectors return (N,1))
        if hasattr(det_scores, "flatten"):
            det_scores = det_scores.flatten()

        # Initialize score_values so it is always bound before the ByteTrack block
        # (det_scores from detection_function may not be assigned in all paths).
        score_values = np.array([])

        # ByteTrack Advanced Tracking
        if use_bytetrack and BYTETracker is not None:
            # BT-06/BT-07: serialize all tracker access under a dedicated lock to
            # prevent concurrent pool workers from corrupting Kalman filter state
            with self._tracker_lock:
                if self.tracker is None:
                    self.tracker = BYTETracker(_BYTETRACK_ARGS(control))

                # Assert to satisfy static type checkers that tracker is instantiated
                assert self.tracker is not None

                # Monotonic per-step sequence number for BT-08 track_history eviction (MEM-08)
                self._tracker_frame_seq += 1
                current_frame_seq = self._tracker_frame_seq

                # Prepare detections for ByteTrack [x1, y1, x2, y2, score]
                img_hw = (int(img.shape[1]), int(img.shape[2]))
                # BT-13: capture confirmed pre-update track IDs so newly spawned
                # unconfirmed tracks in Scene B cannot mask a real scene cut.
                prev_confirmed_ids = {
                    t.track_id
                    for t in self.tracker.tracked_stracks
                    if getattr(t, "is_activated", True)
                }
                if len(det) > 0:
                    # Use actual detection scores; fall back to 0.9 if lengths mismatch
                    scores_for_tracker = (
                        det_scores
                        if len(det_scores) == len(det)
                        else np.full(len(det), 0.9)
                    )
                    tracker_input = np.column_stack([det, scores_for_tracker])
                    online_targets = self.tracker.update(tracker_input, img_hw, img_hw)
                else:
                    online_targets = self.tracker.update(
                        np.empty((0, 5)), img_hw, img_hw
                    )

                # BT-13 / N-H14: scene-cut detection with hysteresis.
                # Ignore 0-detection frames so ByteTrack's track_buffer can coast brief
                # occlusions/blinks. When faces ARE detected (len(det) > 0), compare
                # surviving IDs against the pre-cut confirmed baseline (freezing the
                # baseline once a low-match streak begins so newly activated Scene B
                # tracks do not reset the streak on frame 2).
                if not hasattr(self, "_scene_cut_baseline_ids"):
                    self._scene_cut_baseline_ids = set()
                if len(det) > 0:
                    baseline_ids = (
                        self._scene_cut_baseline_ids
                        if self._low_match_streak > 0 and self._scene_cut_baseline_ids
                        else prev_confirmed_ids
                    )
                    if baseline_ids:
                        survived = sum(
                            1 for t in online_targets if t.track_id in baseline_ids
                        )
                        if (survived / len(baseline_ids)) < 0.3:
                            if self._low_match_streak == 0:
                                self._scene_cut_baseline_ids = set(baseline_ids)
                            self._low_match_streak += 1
                            if self._low_match_streak >= 3:
                                self.tracker = None  # will be re-created with frame_id=0 on next call
                                self._low_match_streak = 0
                                self._scene_cut_baseline_ids.clear()
                                with self._track_history_lock:
                                    self.track_history.clear()
                                online_targets = []
                        else:
                            self._low_match_streak = 0
                            self._scene_cut_baseline_ids.clear()
                    else:
                        self._low_match_streak = 0
                        self._scene_cut_baseline_ids.clear()

                # Snapshot mutable STrack fields while holding _tracker_lock
                target_snapshots = [
                    (t.tlwh.copy(), t.track_id, float(t.score)) for t in online_targets
                ]

            tracked_det = []
            tracked_kpss_5 = []
            tracked_kpss_all = []
            tracked_scores = []
            tracked_ids: list[int | None] = []

            # Exclusive 1-to-1 Hungarian association between ByteTrack boxes and raw
            # detections so two overlapping tracks never steal the same face's keypoints.
            track_bboxes = [
                np.array(
                    [tlwh[0], tlwh[1], tlwh[0] + tlwh[2], tlwh[1] + tlwh[3]],
                    dtype=np.float32,
                )
                for tlwh, _tid, _t_score in target_snapshots
            ]
            track_to_det_idx: dict[int, int] = {}
            min_reassoc_iou = 0.30
            if track_bboxes and len(det) > 0:
                iou_cost = np.ones((len(track_bboxes), len(det)), dtype=np.float64)
                for trk_i, trk_box in enumerate(track_bboxes):
                    for det_j, det_box in enumerate(det):
                        iou_cost[trk_i, det_j] = 1.0 - float(
                            self._calculate_iou(trk_box, det_box)
                        )
                row_ind, col_ind = linear_sum_assignment(iou_cost)
                for trk_i, det_j in zip(row_ind, col_ind):
                    matched_iou = 1.0 - float(iou_cost[trk_i, det_j])
                    if matched_iou >= min_reassoc_iou:
                        track_to_det_idx[int(trk_i)] = int(det_j)

            max_coast_frames = 5
            for trk_i, ((_tlwh, tid, t_score), t_bbox) in enumerate(
                zip(target_snapshots, track_bboxes)
            ):
                match_idx = track_to_det_idx.get(trk_i, -1)

                if match_idx != -1:
                    # Update Cumulative Similarity Score for UI stability
                    with self._track_history_lock:
                        if tid in self.track_history:
                            prev_score = self.track_history[tid]["cum_score"]
                            cum_score = (
                                self.lambda_s * t_score
                                + (1 - self.lambda_s) * prev_score
                            )
                        else:
                            cum_score = t_score
                        # BT-08: record last_seen, bbox, and reset coast counter
                        self.track_history[tid] = {
                            "cum_score": cum_score,
                            "last_seen": current_frame_seq,
                            "kps": np.asarray(
                                kpss_5[match_idx], dtype=np.float32
                            ).copy(),
                            "bbox": t_bbox.copy(),
                            "coast_frames": 0,
                        }

                    tracked_det.append(t_bbox)
                    tracked_kpss_5.append(kpss_5[match_idx])
                    tracked_kpss_all.append(kpss[match_idx])
                    tracked_scores.append(cum_score)
                    tracked_ids.append(int(tid))
                else:
                    # Coasted track: translate last known landmarks along Kalman motion
                    # and cap coasting so stale ghost faces do not drift indefinitely.
                    with self._track_history_lock:
                        hist = self.track_history.get(tid)
                        if hist is not None and hist.get("kps") is not None:
                            coast_frames = int(hist.get("coast_frames", 0)) + 1
                            hist["coast_frames"] = coast_frames
                            if coast_frames <= max_coast_frames:
                                translated_kps = np.asarray(
                                    hist["kps"], dtype=np.float32
                                ).copy()
                                prev_bbox = hist.get("bbox")
                                if prev_bbox is not None and len(prev_bbox) >= 4:
                                    old_cx = 0.5 * (
                                        float(prev_bbox[0]) + float(prev_bbox[2])
                                    )
                                    old_cy = 0.5 * (
                                        float(prev_bbox[1]) + float(prev_bbox[3])
                                    )
                                    new_cx = 0.5 * (float(t_bbox[0]) + float(t_bbox[2]))
                                    new_cy = 0.5 * (float(t_bbox[1]) + float(t_bbox[3]))
                                    translated_kps[:, 0] += new_cx - old_cx
                                    translated_kps[:, 1] += new_cy - old_cy
                                hist["kps"] = translated_kps.copy()
                                hist["bbox"] = t_bbox.copy()
                                tracked_det.append(t_bbox)
                                tracked_kpss_5.append(translated_kps)
                                tracked_kpss_all.append(translated_kps)
                                tracked_scores.append(hist["cum_score"])
                                tracked_ids.append(int(tid))

            # BT-08: evict stale track_history entries (last seen > track_buffer frames ago)
            track_buffer = int(control.get("ByteTrackTrackBufferSlider", 30))
            with self._track_history_lock:
                stale_ids = [
                    tid
                    for tid, data in self.track_history.items()
                    if current_frame_seq - data.get("last_seen", 0) > track_buffer
                ]
                for tid in stale_ids:
                    del self.track_history[tid]

            # Ensure numerical types for math operations
            if tracked_det:
                det = np.array(tracked_det, dtype=np.float32)
                kpss_5 = np.array(tracked_kpss_5, dtype=np.float32)
                # Dense landmarks 'kpss' can remain object if shapes vary,
                # but refine_landmarks logic handles it
                kpss = np.array(tracked_kpss_all, dtype=object)
                score_values = np.array(tracked_scores, dtype=np.float32).flatten()
                track_ids_out: list[int | None] = list(tracked_ids)
            else:
                # BT-12 / BT-14: no confirmed tracks yet (first frame, scene cut, or
                # tracker reset after seek).  Fall back to raw detector output so that
                # swap/edit is applied immediately instead of waiting for ByteTrack to
                # confirm tracks on a subsequent frame.
                if len(det) > 0:
                    score_values = (
                        det_scores
                        if len(det_scores) == len(det)
                        else np.full(len(det), 0.9, dtype=np.float32)
                    )
                    track_ids_out = [None] * len(det)
                    # det, kpss_5, kpss already hold the raw detector output — keep them
                else:
                    det = np.empty((0, 4), dtype=np.float32)
                    kpss_5 = np.empty((0, 5, 2), dtype=np.float32)
                    kpss = np.empty((0,), dtype=object)
                    score_values = np.empty((0,), dtype=np.float32)
                    track_ids_out = []
            _tid_lock = getattr(self, "_last_track_ids_lock", None)
            if _tid_lock is not None:
                with _tid_lock:
                    self.last_track_ids = list(track_ids_out)
            else:
                self.last_track_ids = list(track_ids_out)
        else:
            track_ids_out = [None] * len(det)
            # Concurrent worker calls pass bypass_bytetrack=True; never clobber the
            # sequential detector thread's ByteTrack IDs from a worker thread.
            if not bypass_bytetrack:
                _tid_lock = getattr(self, "_last_track_ids_lock", None)
                if _tid_lock is not None:
                    with _tid_lock:
                        self.last_track_ids = list(track_ids_out)
                else:
                    self.last_track_ids = list(track_ids_out)

        # Optionally refine landmarks (if the user wants detailed landmarks)
        bytetrack_active = use_bytetrack and BYTETracker is not None
        current_scores = score_values if bytetrack_active else det_scores
        if use_landmark_detection and len(det) > 0:
            det_r, kpss_5_r, kpss_r, scores_r = self._refine_landmarks(
                img,
                det,
                kpss_5,
                current_scores,
                use_landmark_detection,
                landmark_detect_mode,
                landmark_score,
                from_points,
                **kwargs,
            )
            return _pack_return(det_r, kpss_5_r, kpss_r, scores_r, track_ids_out)

        return _pack_return(det, kpss_5, kpss, current_scores, track_ids_out)

    def get_last_track_ids(self) -> list[int | None]:
        """Thread-safe snapshot of the last sequential ByteTrack track IDs."""
        _tid_lock = getattr(self, "_last_track_ids_lock", None)
        if _tid_lock is not None:
            with _tid_lock:
                return list(getattr(self, "last_track_ids", []) or [])
        return list(getattr(self, "last_track_ids", []) or [])

    # What tracking carries over from one frame to the next, with its starting value
    _TRACKING_STATE = {
        "tracker": None,
        "track_history": {},
        "_tracker_frame_seq": 0,
        "_low_match_streak": 0,
        "_scene_cut_baseline_ids": set(),
    }

    def copy_tracking(self) -> dict[str, Any]:
        """A copy of the tracking state, for ``run_detect_from``."""
        with self._tracker_lock, self._track_history_lock:
            state = {name: getattr(self, name) for name in self._TRACKING_STATE}
            return copy.deepcopy(state) | {"last_id": BaseTrack._count}

    def run_detect_from(
        self, tracking: dict[str, Any], *args: Any, **kwargs: Any
    ) -> tuple:
        """``run_detect`` with a tracker that starts from ``tracking``.

        The tracker of playback is not touched. An empty ``tracking`` is a tracker
        that has seen nothing yet.
        """
        separate = copy.copy(self)
        state = {n: tracking.get(n, start) for n, start in self._TRACKING_STATE.items()}
        vars(separate).update(copy.deepcopy(state), last_track_ids=[])
        # A new face must not take the number of a face that is already tracked.
        with self._tracker_lock:
            BaseTrack._count = max(BaseTrack._count, tracking.get("last_id", 0))
        try:
            return separate.run_detect(*args, **kwargs)
        finally:
            with self._ort_model_lock:
                self.current_detector_model = separate.current_detector_model

    def reset_tracker(self):
        """Reset the ByteTracker and its history (call on video seek or toggle to discard stale state)."""
        with self._tracker_lock:
            self.tracker = None
            self._low_match_streak = 0
            if hasattr(self, "_scene_cut_baseline_ids"):
                self._scene_cut_baseline_ids.clear()
            # Reset the global track-ID counter inside _tracker_lock so new sessions start from ID 1
            try:
                from app.processors.external.yolox.tracker.basetrack import BaseTrack

                BaseTrack._count = 0
            except ImportError:
                pass
        with self._track_history_lock:
            self.track_history.clear()
        _tid_lock = getattr(self, "_last_track_ids_lock", None)
        if _tid_lock is not None:
            with _tid_lock:
                self.last_track_ids = []
        else:
            self.last_track_ids = []

    def _calculate_iou(self, boxA, boxB):
        """
        Computes the Intersection-over-Union (IoU) between two axis-aligned bounding boxes.

        Args:
            boxA: Sequence [x1, y1, x2, y2] for the first box.
            boxB: Sequence [x1, y1, x2, y2] for the second box.

        Returns:
            float: IoU in [0, 1]. Returns 0.0 when either box has zero area
                   (BT-01: guards against degenerate Kalman predictions).
        """
        # BT-01: guard against division by zero when Kalman prediction produces
        # a degenerate (zero-area) bounding box
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        denominator = float(boxAArea + boxBArea - interArea)
        if denominator <= 0:
            return 0.0
        return interArea / denominator

    def detect_retinaface(self, **kwargs):
        """Runs the RetinaFace detection pipeline."""
        model_name = "RetinaFace"
        ort_session = kwargs.get("ort_session")

        img, input_size, score, rotation_angles = (
            kwargs.get("img"),
            kwargs.get("input_size"),
            kwargs.get("score"),
            kwargs.get("rotation_angles"),
        )
        img_landmark = img.clone() if kwargs.get("use_landmark_detection") else None

        det_img, det_scale, final_input_size = self._prepare_detection_image(
            img, input_size, "retinaface"
        )

        scores_list, bboxes_list, kpss_list = [], [], []
        cx, cy = final_input_size[0] / 2, final_input_size[1] / 2
        do_rotation = len(rotation_angles) > 1

        for angle in rotation_angles:
            if angle != 0:
                aimg, M = faceutil.transform(
                    det_img, (cx, cy), max(final_input_size), 1.0, angle
                )
                IM = faceutil.invertAffineTransform(M)
                aimg = torch.unsqueeze(aimg, 0).contiguous()
            else:
                IM, aimg = None, torch.unsqueeze(det_img, 0).contiguous()

            io_binding = ort_session.io_binding()
            io_binding.bind_input(
                name="input.1",
                device_type=self.models_processor.device_type,
                device_id=self.models_processor.binding_device_id,
                element_type=np.float32,
                shape=aimg.size(),
                buffer_ptr=aimg.data_ptr(),
            )
            for i in [
                "448",
                "471",
                "494",
                "451",
                "474",
                "497",
                "454",
                "477",
                "500",
            ]:
                io_binding.bind_output(
                    i,
                    self.models_processor.device_type,
                    self.models_processor.binding_device_id,
                )
            # Run the model with lazy build handling
            net_outs = self._run_model_with_lazy_build_check(
                model_name, ort_session, io_binding
            )

            input_height, input_width = aimg.shape[2], aimg.shape[3]
            fmc = 3
            # Process outputs from each feature map stride (8, 16, 32)
            for idx, stride in enumerate([8, 16, 32]):
                # Get scores, bbox predictions, and keypoint predictions
                scores, bbox_preds, kps_preds = (
                    net_outs[idx],
                    net_outs[idx + fmc] * stride,
                    net_outs[idx + fmc * 2] * stride,
                )
                height, width = input_height // stride, input_width // stride

                # Generate anchor centers (cache them for efficiency)
                key = (height, width, stride)
                with self._center_cache_lock:
                    anchor_centers = self.center_cache.get(key)
                if anchor_centers is None:
                    anchor_centers = np.stack(
                        np.mgrid[:height, :width][::-1], axis=-1
                    ).astype(np.float32)
                    anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                    anchor_centers = np.stack([anchor_centers] * 2, axis=1).reshape(
                        (-1, 2)
                    )
                    with self._center_cache_lock:
                        if len(self.center_cache) < 100:
                            self.center_cache[key] = anchor_centers

                # Filter detections by score BEFORE decoding anchors (avoids decoding ~16,800 boxes)
                pos_inds = np.where(scores >= score)[0]
                if pos_inds.size == 0:
                    continue

                ac = anchor_centers[pos_inds]
                bp = bbox_preds[pos_inds]
                kp = kps_preds[pos_inds]
                pos_scores = scores[pos_inds]

                pos_bboxes = np.stack(
                    [
                        ac[:, 0] - bp[:, 0],
                        ac[:, 1] - bp[:, 1],
                        ac[:, 0] + bp[:, 2],
                        ac[:, 1] + bp[:, 3],
                    ],
                    axis=-1,
                )

                # If rotated, transform bboxes back to original orientation
                if angle != 0 and len(pos_bboxes) > 0:
                    pos_bboxes = self._unrotate_bboxes(pos_bboxes, IM)

                # Calculate keypoints from filtered anchor centers and predictions
                preds = [
                    item
                    for i in range(0, kp.shape[1], 2)
                    for item in (
                        ac[:, i % 2] + kp[:, i],
                        ac[:, i % 2 + 1] + kp[:, i + 1],
                    )
                ]
                pos_kpss = np.stack(preds, axis=-1).reshape((-1, 5, 2))

                # Handle multi-rotation logic (filter by pose-tolerant roll angle)
                if do_rotation:
                    for i in range(len(pos_kpss)):
                        kps_i = pos_kpss[i]
                        if not np.all(np.isfinite(kps_i)) or (
                            np.ptp(kps_i[:, 0]) <= 1e-3 and np.ptp(kps_i[:, 1]) <= 1e-3
                        ):
                            pos_scores[i] = -np.inf
                            continue
                        roll_angle_deg = faceutil.estimate_face_roll_angle_deg(kps_i)
                        # Discard faces that are sideways/upside-down in this rotated pass
                        if abs(roll_angle_deg) > 60.0:
                            pos_scores[i] = 0.0
                        if angle != 0:
                            pos_kpss[i] = faceutil.trans_points2d(pos_kpss[i], IM)
                    # Re-filter based on the new scores
                    pos_inds = np.where(pos_scores >= score)[0]
                    pos_scores, pos_bboxes, pos_kpss = (
                        pos_scores[pos_inds],
                        pos_bboxes[pos_inds],
                        pos_kpss[pos_inds],
                    )
                elif angle != 0:
                    for i in range(len(pos_kpss)):
                        pos_kpss[i] = faceutil.trans_points2d(pos_kpss[i], IM)
                kpss_list.append(pos_kpss)
                bboxes_list.append(pos_bboxes)
                scores_list.append(pos_scores)

        # Filter all collected detections (from all angles/strides) using GPU NMS
        det, kpss, score_values = self._filter_detections_gpu(
            scores_list,
            bboxes_list,
            kpss_list,
            img.shape[1],
            img.shape[2],
            det_scale,
            kwargs.get("max_num"),
            has_rotations=len(rotation_angles) > 1,
        )
        if det is None:
            return (
                np.empty((0, 4)),
                np.empty((0, 5, 2)),
                np.empty((0, 5, 2)),
                np.empty((0,)),
            )

        # Optionally refine landmarks with a secondary model
        return self._refine_landmarks(img_landmark, det, kpss, score_values, **kwargs)

    def detect_scrdf(self, **kwargs):
        """Runs the SCRFD detection pipeline."""
        model_name = "SCRFD2.5g"
        ort_session = kwargs.get("ort_session")

        img, input_size, score, rotation_angles = (
            kwargs.get("img"),
            kwargs.get("input_size"),
            kwargs.get("score"),
            kwargs.get("rotation_angles"),
        )
        img_landmark = img.clone() if kwargs.get("use_landmark_detection") else None

        det_img, det_scale, final_input_size = self._prepare_detection_image(
            img, input_size, "scrfd"
        )

        scores_list, bboxes_list, kpss_list = [], [], []
        cx, cy = final_input_size[0] / 2, final_input_size[1] / 2
        do_rotation = len(rotation_angles) > 1
        input_name = ort_session.get_inputs()[0].name
        output_names = [o.name for o in ort_session.get_outputs()]

        for angle in rotation_angles:
            if angle != 0:
                aimg, M = faceutil.transform(
                    det_img, (cx, cy), max(final_input_size), 1.0, angle
                )
                IM = faceutil.invertAffineTransform(M)
                aimg = torch.unsqueeze(aimg, 0).contiguous()
            else:
                IM, aimg = None, torch.unsqueeze(det_img, 0).contiguous()

            io_binding = ort_session.io_binding()

            io_binding.bind_input(
                name=input_name,
                device_type=self.models_processor.device_type,
                device_id=self.models_processor.binding_device_id,
                element_type=np.float32,
                shape=aimg.size(),
                buffer_ptr=aimg.data_ptr(),
            )
            for name in output_names:
                io_binding.bind_output(
                    name,
                    self.models_processor.device_type,
                    self.models_processor.binding_device_id,
                )

            # Run the model with lazy build handling
            net_outs = self._run_model_with_lazy_build_check(
                model_name, ort_session, io_binding
            )
            input_height, input_width = aimg.shape[2], aimg.shape[3]
            fmc = 3
            # Process outputs from each feature map stride (8, 16, 32)
            for idx, stride in enumerate([8, 16, 32]):
                # Get scores, bbox predictions, and keypoint predictions
                scores, bbox_preds, kps_preds = (
                    net_outs[idx],
                    net_outs[idx + fmc] * stride,
                    net_outs[idx + fmc * 2] * stride,
                )
                height, width = input_height // stride, input_width // stride

                # Generate anchor centers (cache them for efficiency)
                key = (height, width, stride)
                with self._center_cache_lock:
                    anchor_centers = self.center_cache.get(key)
                if anchor_centers is None:
                    anchor_centers = np.stack(
                        np.mgrid[:height, :width][::-1], axis=-1
                    ).astype(np.float32)
                    anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                    anchor_centers = np.stack([anchor_centers] * 2, axis=1).reshape(
                        (-1, 2)
                    )
                    with self._center_cache_lock:
                        if len(self.center_cache) < 100:
                            self.center_cache[key] = anchor_centers

                # Filter detections by score BEFORE decoding anchors (avoids decoding ~16,800 boxes)
                pos_inds = np.where(scores >= score)[0]
                if pos_inds.size == 0:
                    continue

                ac = anchor_centers[pos_inds]
                bp = bbox_preds[pos_inds]
                kp = kps_preds[pos_inds]
                pos_scores = scores[pos_inds]

                pos_bboxes = np.stack(
                    [
                        ac[:, 0] - bp[:, 0],
                        ac[:, 1] - bp[:, 1],
                        ac[:, 0] + bp[:, 2],
                        ac[:, 1] + bp[:, 3],
                    ],
                    axis=-1,
                )

                # If rotated, transform bboxes back to original orientation
                if angle != 0 and len(pos_bboxes) > 0:
                    pos_bboxes = self._unrotate_bboxes(pos_bboxes, IM)

                # Calculate keypoints from filtered anchor centers and predictions
                preds = [
                    item
                    for i in range(0, kp.shape[1], 2)
                    for item in (
                        ac[:, i % 2] + kp[:, i],
                        ac[:, i % 2 + 1] + kp[:, i + 1],
                    )
                ]
                pos_kpss = np.stack(preds, axis=-1).reshape((-1, 5, 2))

                # Handle multi-rotation logic (filter by pose-tolerant roll angle)
                if do_rotation:
                    for i in range(len(pos_kpss)):
                        kps_i = pos_kpss[i]
                        if not np.all(np.isfinite(kps_i)) or (
                            np.ptp(kps_i[:, 0]) <= 1e-3 and np.ptp(kps_i[:, 1]) <= 1e-3
                        ):
                            pos_scores[i] = -np.inf
                            continue
                        roll_angle_deg = faceutil.estimate_face_roll_angle_deg(kps_i)
                        # Discard faces that are sideways/upside-down in this rotated pass
                        if abs(roll_angle_deg) > 60.0:
                            pos_scores[i] = 0.0
                        if angle != 0:
                            pos_kpss[i] = faceutil.trans_points2d(pos_kpss[i], IM)
                    # Re-filter based on the new scores
                    pos_inds = np.where(pos_scores >= score)[0]
                    pos_scores, pos_bboxes, pos_kpss = (
                        pos_scores[pos_inds],
                        pos_bboxes[pos_inds],
                        pos_kpss[pos_inds],
                    )
                elif angle != 0:
                    for i in range(len(pos_kpss)):
                        pos_kpss[i] = faceutil.trans_points2d(pos_kpss[i], IM)
                kpss_list.append(pos_kpss)
                bboxes_list.append(pos_bboxes)
                scores_list.append(pos_scores)

        # Filter all collected detections (from all angles/strides) using GPU NMS
        det, kpss, score_values = self._filter_detections_gpu(
            scores_list,
            bboxes_list,
            kpss_list,
            img.shape[1],
            img.shape[2],
            det_scale,
            kwargs.get("max_num"),
            has_rotations=len(rotation_angles) > 1,
        )
        if det is None:
            return (
                np.empty((0, 4)),
                np.empty((0, 5, 2)),
                np.empty((0, 5, 2)),
                np.empty((0,)),
            )

        # Optionally refine landmarks with a secondary model
        return self._refine_landmarks(img_landmark, det, kpss, score_values, **kwargs)

    def detect_yoloface(self, **kwargs):
        """Runs the Yolov8-face detection pipeline."""
        model_name = "YoloFace8n"
        ort_session = kwargs.get("ort_session")

        img, score, rotation_angles = (
            kwargs.get("img"),
            kwargs.get("score"),
            kwargs.get("rotation_angles"),
        )
        img_landmark = img.clone() if kwargs.get("use_landmark_detection") else None

        input_size = (640, 640)
        # _prepare_detection_image returns uint8 CHW tensor for yolo mode
        det_img, det_scale, final_input_size = self._prepare_detection_image(
            img, input_size, "yolo"
        )

        scores_list, bboxes_list, kpss_list = [], [], []
        cx, cy = final_input_size[0] / 2, final_input_size[1] / 2
        do_rotation = len(rotation_angles) > 1

        for angle in rotation_angles:
            if angle != 0:
                aimg, M = faceutil.transform(
                    det_img, (cx, cy), 640, 1.0, angle
                )  # Rotates uint8
                IM = faceutil.invertAffineTransform(M)
            else:
                IM, aimg = None, det_img  # aimg is uint8 CHW

            # Note: Convert to float and normalize AFTER rotation, before binding
            aimg_prepared = aimg.to(torch.float32) / 255.0
            aimg_prepared = torch.unsqueeze(
                aimg_prepared, 0
            ).contiguous()  # Add batch dim

            io_binding = ort_session.io_binding()
            io_binding.bind_input(
                name="images",
                device_type=self.models_processor.device_type,
                device_id=self.models_processor.binding_device_id,
                element_type=np.float32,
                shape=aimg_prepared.size(),  # Use shape of prepared tensor
                buffer_ptr=aimg_prepared.data_ptr(),  # Use data_ptr of prepared tensor
            )
            io_binding.bind_output(
                "output0",
                self.models_processor.device_type,
                self.models_processor.binding_device_id,
            )
            # Run the model with lazy build handling
            net_outs = self._run_model_with_lazy_build_check(
                model_name, ort_session, io_binding
            )

            outputs = np.squeeze(net_outs).T
            bbox_raw, score_raw, kps_raw, *_ = np.split(outputs, [4, 5], axis=1)
            # Flatten score_raw before comparison
            score_raw_flat = score_raw.flatten()
            keep_indices = np.where(score_raw_flat > score)[0]

            if keep_indices.size > 0:  # Check size instead of any() for numpy arrays
                bbox_raw, kps_raw, score_raw = (
                    bbox_raw[keep_indices],
                    kps_raw[keep_indices],
                    score_raw[keep_indices],  # Keep score_raw as [N, 1] or similar
                )
                # Convert (center_x, center_y, w, h) to (x1, y1, x2, y2)
                bboxes_raw = np.stack(
                    (
                        bbox_raw[:, 0] - bbox_raw[:, 2] / 2,
                        bbox_raw[:, 1] - bbox_raw[:, 3] / 2,
                        bbox_raw[:, 0] + bbox_raw[:, 2] / 2,
                        bbox_raw[:, 1] + bbox_raw[:, 3] / 2,
                    ),
                    axis=-1,
                )
                if angle != 0 and len(bboxes_raw) > 0:
                    bboxes_raw = self._unrotate_bboxes(bboxes_raw, IM)

                # Reshape keypoints
                kpss_raw = np.stack(
                    [
                        np.array([[kps[i], kps[i + 1]] for i in range(0, len(kps), 3)])
                        for kps in kps_raw
                    ]
                )

                # Handle multi-rotation logic (filtering by face orientation)
                if do_rotation:
                    score_raw_flat_filtered = (
                        score_raw.flatten()
                    )  # Flatten again after filtering
                    for i in range(len(kpss_raw)):
                        kps_i = kpss_raw[i]
                        if not np.all(np.isfinite(kps_i)) or (
                            np.ptp(kps_i[:, 0]) <= 1e-3 and np.ptp(kps_i[:, 1]) <= 1e-3
                        ):
                            score_raw_flat_filtered[i] = -np.inf
                            continue
                        roll_angle_deg = faceutil.estimate_face_roll_angle_deg(kps_i)
                        if abs(roll_angle_deg) > 60.0:
                            score_raw_flat_filtered[i] = (
                                0.0  # Modify the flattened copy
                            )
                        if angle != 0:
                            kpss_raw[i] = faceutil.trans_points2d(kpss_raw[i], IM)

                    # Filter again based on the modified scores
                    keep_indices_rot = np.where(score_raw_flat_filtered >= score)[0]
                    score_raw = score_raw[keep_indices_rot]
                    bboxes_raw = bboxes_raw[keep_indices_rot]
                    kpss_raw = kpss_raw[keep_indices_rot]
                elif angle != 0:
                    for i in range(len(kpss_raw)):
                        kpss_raw[i] = faceutil.trans_points2d(kpss_raw[i], IM)

                # Ensure score_raw has the correct shape [N, 1] before appending
                if score_raw.ndim == 1:
                    score_raw = score_raw[:, np.newaxis]

                # Check if there are still detections after rotation filtering
                if score_raw.size > 0:
                    kpss_list.append(kpss_raw)
                    bboxes_list.append(bboxes_raw)
                    scores_list.append(score_raw)

        det, kpss, score_values = self._filter_detections_gpu(
            scores_list,
            bboxes_list,
            kpss_list,
            img.shape[1],
            img.shape[2],
            det_scale,
            kwargs.get("max_num"),
            has_rotations=len(rotation_angles) > 1,
        )
        if det is None:
            return (
                np.empty((0, 4)),
                np.empty((0, 5, 2)),
                np.empty((0, 5, 2)),
                np.empty((0,)),
            )

        return self._refine_landmarks(img_landmark, det, kpss, score_values, **kwargs)

    @staticmethod
    def _synthesize_kps_from_bboxes(bboxes: np.ndarray) -> np.ndarray:
        """
        Estimates 5-point facial landmarks from bounding boxes for keypoint-less
        detectors (e.g. Yolov11 VR180).

        The canonical ArcFace keypoint template is placed inside each box, giving
        a rough frontal-facing landmark set. This keeps the shared detection
        pipeline working (geometric KPS validation, recognition, optional
        landmark refinement) even though the detector itself produces no
        keypoints. When landmark detection is enabled these points are refined by
        the dedicated landmark model; in VR180 mode the detector's landmarks are
        ignored entirely (landmarks are re-detected on each perspective crop).

        Args:
            bboxes (np.ndarray): Array of shape (N, 4) in [x1, y1, x2, y2] format.

        Returns:
            np.ndarray: Landmarks of shape (N, 5, 2).
        """
        bboxes = np.asarray(bboxes, dtype=np.float32)
        if bboxes.ndim != 2 or bboxes.shape[0] == 0:
            return np.empty((0, 5, 2), dtype=np.float32)

        x1 = bboxes[:, 0:1]
        y1 = bboxes[:, 1:2]
        w = bboxes[:, 2:3] - bboxes[:, 0:1]
        h = bboxes[:, 3:4] - bboxes[:, 1:2]

        fx = _KPS_TEMPLATE_FRACTIONS[:, 0][np.newaxis, :]  # (1, 5)
        fy = _KPS_TEMPLATE_FRACTIONS[:, 1][np.newaxis, :]  # (1, 5)

        kx = x1 + w * fx  # (N, 5)
        ky = y1 + h * fy  # (N, 5)
        return np.stack([kx, ky], axis=-1).astype(np.float32)  # (N, 5, 2)

    def detect_yoloface11_vr180(self, **kwargs):
        """
        Runs the Yolov11-face (VR180) detection pipeline.

        Unlike RetinaFace/SCRFD/Yolov8, does NOT output facial keypoints. Its single
        output tensor has shape [1, 5, N] = (cx, cy, w, h, score) per anchor, so
        5-point landmarks are synthesised from each box via
        `_synthesize_kps_from_bboxes`.
        """
        model_name = "YoloFace11nVR180"
        ort_session = kwargs.get("ort_session")

        img, score, rotation_angles = (
            kwargs.get("img"),
            kwargs.get("score"),
            kwargs.get("rotation_angles"),
        )
        img_landmark = img.clone() if kwargs.get("use_landmark_detection") else None

        input_size = (640, 640)
        # _prepare_detection_image returns uint8 CHW tensor for yolo mode
        det_img, det_scale, final_input_size = self._prepare_detection_image(
            img, input_size, "yolo"
        )

        scores_list, bboxes_list, kpss_list, angles_list = [], [], [], []
        cx, cy = final_input_size[0] / 2, final_input_size[1] / 2

        for angle in rotation_angles:
            if angle != 0:
                aimg, M = faceutil.transform(
                    det_img, (cx, cy), input_size[0], 1.0, angle
                )  # Rotates uint8
                IM = faceutil.invertAffineTransform(M)
            else:
                IM, aimg = None, det_img  # aimg is uint8 CHW

            # Convert to float and normalize AFTER rotation, before binding
            aimg_prepared = aimg.to(torch.float32) / 255.0
            aimg_prepared = torch.unsqueeze(
                aimg_prepared, 0
            ).contiguous()  # Add batch dim

            io_binding = ort_session.io_binding()
            io_binding.bind_input(
                name="images",
                device_type=self.models_processor.device_type,
                device_id=self.models_processor.binding_device_id,
                element_type=np.float32,
                shape=aimg_prepared.size(),
                buffer_ptr=aimg_prepared.data_ptr(),
            )
            io_binding.bind_output(
                "output0",
                self.models_processor.device_type,
                self.models_processor.binding_device_id,
            )
            # Run the model with lazy build handling
            net_outs = self._run_model_with_lazy_build_check(
                model_name, ort_session, io_binding
            )

            # Output [1, 5, N] -> [N, 5] where columns are (cx, cy, w, h, score).
            outputs = np.squeeze(net_outs).T
            bbox_raw, score_raw = outputs[:, :4], outputs[:, 4:5]
            # Flatten score_raw before comparison
            score_raw_flat = score_raw.flatten()
            keep_indices = np.where(score_raw_flat > score)[0]

            if keep_indices.size > 0:
                bbox_raw, score_raw = bbox_raw[keep_indices], score_raw[keep_indices]
                # Convert (center_x, center_y, w, h) to (x1, y1, x2, y2)
                bboxes_raw = np.stack(
                    (
                        bbox_raw[:, 0] - bbox_raw[:, 2] / 2,
                        bbox_raw[:, 1] - bbox_raw[:, 3] / 2,
                        bbox_raw[:, 0] + bbox_raw[:, 2] / 2,
                        bbox_raw[:, 1] + bbox_raw[:, 3] / 2,
                    ),
                    axis=-1,
                )
                # Synthesise 5-point landmarks in upright rotated space BEFORE un-rotating
                # so rotated detections keep correctly oriented eye/nose/mouth geometry.
                kpss_raw = self._synthesize_kps_from_bboxes(bboxes_raw)
                if angle != 0 and len(bboxes_raw) > 0:
                    bboxes_raw = self._unrotate_bboxes(bboxes_raw, IM)
                    for i in range(len(kpss_raw)):
                        kpss_raw[i] = faceutil.trans_points2d(kpss_raw[i], IM)

                # Ensure score_raw has the correct shape [N, 1] before appending
                if score_raw.ndim == 1:
                    score_raw = score_raw[:, np.newaxis]

                if score_raw.size > 0:
                    angles_list.append(int(angle))
                    kpss_list.append(kpss_raw)
                    bboxes_list.append(bboxes_raw)
                    scores_list.append(score_raw)

        scores_list, bboxes_list, kpss_list = self._filter_box_only_rotated_duplicates(
            angles_list, scores_list, bboxes_list, kpss_list
        )
        det, kpss, score_values = self._filter_detections_gpu(
            scores_list,
            bboxes_list,
            kpss_list,
            img.shape[1],
            img.shape[2],
            det_scale,
            kwargs.get("max_num"),
            has_rotations=len(rotation_angles) > 1,
            use_keypoint_nms=False,
        )
        if det is None:
            return (
                np.empty((0, 4)),
                np.empty((0, 5, 2)),
                np.empty((0, 5, 2)),
                np.empty((0,)),
            )

        return self._refine_landmarks(img_landmark, det, kpss, score_values, **kwargs)

    @staticmethod
    def _filter_box_only_rotated_duplicates(
        angles_list: list[int],
        scores_list: list[np.ndarray],
        bboxes_list: list[np.ndarray],
        kpss_list: list[np.ndarray],
        iou_threshold: float = 0.40,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Prefer upright angle-0 hits over overlapping non-zero-angle box-only hits.

        Box-only VR180 YOLO detectors emit no orientation signal and synthesize 5-pt
        landmarks from the rotated box orientation. Dropping non-zero-angle boxes
        that overlap an angle-0 hit (IoU >= iou_threshold) prevents a marginally
        higher-scoring 90/180/270-deg box from flipping synthetic kpss_5 in 2D mode.
        """
        angle0_chunks = [
            b for ang, b in zip(angles_list, bboxes_list) if ang == 0 and len(b) > 0
        ]
        if not angle0_chunks:
            return scores_list, bboxes_list, kpss_list
        angle0_boxes = np.vstack(angle0_chunks)
        a0_x1 = angle0_boxes[:, 0]
        a0_y1 = angle0_boxes[:, 1]
        a0_x2 = angle0_boxes[:, 2]
        a0_y2 = angle0_boxes[:, 3]
        a0_area = np.maximum(0.0, a0_x2 - a0_x1) * np.maximum(0.0, a0_y2 - a0_y1)

        out_scores: list[np.ndarray] = []
        out_bboxes: list[np.ndarray] = []
        out_kpss: list[np.ndarray] = []
        for ang, sc, bb, kp in zip(angles_list, scores_list, bboxes_list, kpss_list):
            if ang == 0 or len(bb) == 0:
                out_scores.append(sc)
                out_bboxes.append(bb)
                out_kpss.append(kp)
                continue
            bx1 = bb[:, 0:1]
            by1 = bb[:, 1:2]
            bx2 = bb[:, 2:3]
            by2 = bb[:, 3:4]
            b_area = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
            inter_w = np.maximum(
                0.0,
                np.minimum(bx2, a0_x2[None, :]) - np.maximum(bx1, a0_x1[None, :]),
            )
            inter_h = np.maximum(
                0.0,
                np.minimum(by2, a0_y2[None, :]) - np.maximum(by1, a0_y1[None, :]),
            )
            inter = inter_w * inter_h
            union = np.maximum(b_area + a0_area[None, :] - inter, 1e-6)
            max_iou = (inter / union).max(axis=1)
            keep = max_iou < iou_threshold
            if np.any(keep):
                out_scores.append(sc[keep])
                out_bboxes.append(bb[keep])
                out_kpss.append(kp[keep])
        return out_scores, out_bboxes, out_kpss

    def detect_yoloface12_vr180(self, **kwargs):
        """
        Runs the Yolov12-face (VR180) detection pipeline.

        Unlike RetinaFace/SCRFD/Yolov8, does NOT output facial keypoints. Its single
        output tensor has shape [1, 5, N] = (cx, cy, w, h, score) per anchor, so
        5-point landmarks are synthesised from each box via
        `_synthesize_kps_from_bboxes`.
        """
        model_name = "YoloFace12nVR180"
        ort_session = kwargs.get("ort_session")

        img, score, rotation_angles = (
            kwargs.get("img"),
            kwargs.get("score"),
            kwargs.get("rotation_angles"),
        )
        img_landmark = img.clone() if kwargs.get("use_landmark_detection") else None

        input_size = (640, 640)
        # _prepare_detection_image returns uint8 CHW tensor for yolo mode
        det_img, det_scale, final_input_size = self._prepare_detection_image(
            img, input_size, "yolo"
        )

        scores_list, bboxes_list, kpss_list, angles_list = [], [], [], []
        cx, cy = final_input_size[0] / 2, final_input_size[1] / 2

        for angle in rotation_angles:
            if angle != 0:
                aimg, M = faceutil.transform(
                    det_img, (cx, cy), input_size[0], 1.0, angle
                )  # Rotates uint8
                IM = faceutil.invertAffineTransform(M)
            else:
                IM, aimg = None, det_img  # aimg is uint8 CHW

            # Convert to float and normalize AFTER rotation, before binding
            aimg_prepared = aimg.to(torch.float32) / 255.0
            aimg_prepared = torch.unsqueeze(
                aimg_prepared, 0
            ).contiguous()  # Add batch dim

            io_binding = ort_session.io_binding()
            io_binding.bind_input(
                name="images",
                device_type=self.models_processor.device_type,
                device_id=self.models_processor.binding_device_id,
                element_type=np.float32,
                shape=aimg_prepared.size(),
                buffer_ptr=aimg_prepared.data_ptr(),
            )
            io_binding.bind_output(
                "output0",
                self.models_processor.device_type,
                self.models_processor.binding_device_id,
            )
            # Run the model with lazy build handling
            net_outs = self._run_model_with_lazy_build_check(
                model_name, ort_session, io_binding
            )

            # Output [1, 5, N] -> [N, 5] where columns are (cx, cy, w, h, score).
            outputs = np.squeeze(net_outs).T
            bbox_raw, score_raw = outputs[:, :4], outputs[:, 4:5]
            # Flatten score_raw before comparison
            score_raw_flat = score_raw.flatten()
            keep_indices = np.where(score_raw_flat > score)[0]

            if keep_indices.size > 0:
                bbox_raw, score_raw = bbox_raw[keep_indices], score_raw[keep_indices]
                # Convert (center_x, center_y, w, h) to (x1, y1, x2, y2)
                bboxes_raw = np.stack(
                    (
                        bbox_raw[:, 0] - bbox_raw[:, 2] / 2,
                        bbox_raw[:, 1] - bbox_raw[:, 3] / 2,
                        bbox_raw[:, 0] + bbox_raw[:, 2] / 2,
                        bbox_raw[:, 1] + bbox_raw[:, 3] / 2,
                    ),
                    axis=-1,
                )
                # Synthesise 5-point landmarks in upright rotated space BEFORE un-rotating
                # so rotated detections keep correctly oriented eye/nose/mouth geometry.
                kpss_raw = self._synthesize_kps_from_bboxes(bboxes_raw)
                if angle != 0 and len(bboxes_raw) > 0:
                    bboxes_raw = self._unrotate_bboxes(bboxes_raw, IM)
                    for i in range(len(kpss_raw)):
                        kpss_raw[i] = faceutil.trans_points2d(kpss_raw[i], IM)

                # Ensure score_raw has the correct shape [N, 1] before appending
                if score_raw.ndim == 1:
                    score_raw = score_raw[:, np.newaxis]

                if score_raw.size > 0:
                    angles_list.append(int(angle))
                    kpss_list.append(kpss_raw)
                    bboxes_list.append(bboxes_raw)
                    scores_list.append(score_raw)

        scores_list, bboxes_list, kpss_list = self._filter_box_only_rotated_duplicates(
            angles_list, scores_list, bboxes_list, kpss_list
        )
        det, kpss, score_values = self._filter_detections_gpu(
            scores_list,
            bboxes_list,
            kpss_list,
            img.shape[1],
            img.shape[2],
            det_scale,
            kwargs.get("max_num"),
            has_rotations=len(rotation_angles) > 1,
            use_keypoint_nms=False,
        )
        if det is None:
            return (
                np.empty((0, 4)),
                np.empty((0, 5, 2)),
                np.empty((0, 5, 2)),
                np.empty((0,)),
            )

        return self._refine_landmarks(img_landmark, det, kpss, score_values, **kwargs)

    def detect_yunet(self, **kwargs):
        """Runs the Yunet detection pipeline."""
        model_name = "YunetN"
        ort_session = kwargs.get("ort_session")

        img, score, rotation_angles = (
            kwargs.get("img"),
            kwargs.get("score"),
            kwargs.get("rotation_angles"),
        )
        img_landmark = img.clone() if kwargs.get("use_landmark_detection") else None

        input_size = (640, 640)
        # _prepare_detection_image returns uint8 CHW BGR tensor for yunet mode
        det_img, det_scale, final_input_size = self._prepare_detection_image(
            img, input_size, "yunet"
        )

        scores_list, bboxes_list, kpss_list = [], [], []
        cx, cy = final_input_size[0] / 2, final_input_size[1] / 2
        do_rotation = len(rotation_angles) > 1
        input_name = ort_session.get_inputs()[0].name
        output_names = [o.name for o in ort_session.get_outputs()]

        for angle in rotation_angles:
            if angle != 0:
                aimg, M = faceutil.transform(
                    det_img, (cx, cy), 640, 1.0, angle
                )  # Rotates uint8 BGR
                IM = faceutil.invertAffineTransform(M)
            else:
                IM, aimg = None, det_img  # aimg is uint8 CHW BGR

            # Note: Convert to float AFTER rotation, before binding
            aimg_prepared = aimg.to(dtype=torch.float32)
            aimg_prepared = torch.unsqueeze(
                aimg_prepared, 0
            ).contiguous()  # Add batch dim

            io_binding = ort_session.io_binding()

            io_binding.bind_input(
                name=input_name,
                device_type=self.models_processor.device_type,
                device_id=self.models_processor.binding_device_id,
                element_type=np.float32,
                shape=aimg_prepared.size(),  # Use shape of prepared tensor
                buffer_ptr=aimg_prepared.data_ptr(),  # Use data_ptr of prepared tensor
            )
            for name in output_names:
                io_binding.bind_output(
                    name,
                    self.models_processor.device_type,
                    self.models_processor.binding_device_id,
                )

            # Run the model with lazy build handling
            net_outs = self._run_model_with_lazy_build_check(
                model_name, ort_session, io_binding
            )
            strides = [8, 16, 32]
            for idx, stride in enumerate(strides):
                # Get predictions from the current stride
                cls_pred, obj_pred, reg_pred, kps_pred = (
                    net_outs[idx].reshape(-1, 1),
                    net_outs[idx + len(strides)].reshape(-1, 1),
                    net_outs[idx + len(strides) * 2].reshape(-1, 4),
                    net_outs[idx + len(strides) * 3].reshape(-1, 5 * 2),
                )

                # Generate/retrieve anchor centers (thread-safe under _center_cache_lock)
                key = (tuple(final_input_size), stride)
                with self._center_cache_lock:
                    anchor_centers = self.center_cache.get(key)
                if anchor_centers is None:
                    anchor_centers = np.stack(
                        np.mgrid[
                            : (final_input_size[1] // stride),
                            : (final_input_size[0] // stride),
                        ][::-1],
                        axis=-1,
                    )
                    anchor_centers = (
                        (anchor_centers * stride).astype(np.float32).reshape(-1, 2)
                    )
                    with self._center_cache_lock:
                        if len(self.center_cache) < 100:  # Added limit to cache size
                            self.center_cache[key] = anchor_centers

                # OpenCV Zoo YuNet calibrated score = sqrt(cls * obj)
                scores_val = np.sqrt(np.clip(cls_pred * obj_pred, 0.0, None))
                # Flatten scores_val before comparison
                scores_val_flat = scores_val.flatten()
                pos_inds = np.where(scores_val_flat >= score)[0]

                # Ensure pos_inds is not empty before proceeding
                if pos_inds.size == 0:
                    continue

                # Calculate bboxes for positive detections
                bbox_cxy = (
                    reg_pred[pos_inds, :2] * stride + anchor_centers[pos_inds, :]
                )  # Filter anchor_centers too
                bbox_wh = np.exp(np.clip(reg_pred[pos_inds, 2:], -10.0, 10.0)) * stride

                bboxes = np.stack(
                    [
                        (bbox_cxy[:, 0] - bbox_wh[:, 0] / 2.0),
                        (bbox_cxy[:, 1] - bbox_wh[:, 1] / 2.0),
                        (bbox_cxy[:, 0] + bbox_wh[:, 0] / 2.0),
                        (bbox_cxy[:, 1] + bbox_wh[:, 1] / 2.0),
                    ],
                    axis=-1,
                )
                pos_scores = scores_val[pos_inds]  # Filter scores
                pos_bboxes = bboxes  # bboxes is already filtered

                # If rotated, transform bboxes back
                if angle != 0 and len(pos_bboxes) > 0:
                    pos_bboxes = self._unrotate_bboxes(pos_bboxes, IM)

                # Calculate keypoints for positive detections
                kps_pred_filtered = kps_pred[pos_inds]
                anchor_centers_filtered = anchor_centers[pos_inds]

                kpss = np.concatenate(
                    [
                        (
                            (kps_pred_filtered[:, [2 * i, 2 * i + 1]] * stride)
                            + anchor_centers_filtered
                        )
                        for i in range(5)
                    ],
                    axis=-1,
                )
                kpss = kpss.reshape(
                    (kpss.shape[0], -1, 2)
                )  # Reshape based on filtered count
                pos_kpss = kpss  # Already filtered

                # Handle multi-rotation logic (filtering by face orientation)
                if do_rotation:
                    pos_scores_flat_filtered = (
                        pos_scores.flatten()
                    )  # Flatten again after filtering
                    for i in range(len(pos_kpss)):
                        kps_i = pos_kpss[i]
                        if not np.all(np.isfinite(kps_i)) or (
                            np.ptp(kps_i[:, 0]) <= 1e-3 and np.ptp(kps_i[:, 1]) <= 1e-3
                        ):
                            pos_scores_flat_filtered[i] = -np.inf
                            continue
                        roll_angle_deg = faceutil.estimate_face_roll_angle_deg(kps_i)
                        if abs(roll_angle_deg) > 60.0:
                            pos_scores_flat_filtered[i] = (
                                0.0  # Modify the flattened copy
                            )
                        if angle != 0:
                            pos_kpss[i] = faceutil.trans_points2d(pos_kpss[i], IM)

                    # Filter again based on the modified scores
                    pos_inds_rot = np.where(pos_scores_flat_filtered >= score)[0]
                    pos_scores = pos_scores[pos_inds_rot]
                    pos_bboxes = pos_bboxes[pos_inds_rot]
                    pos_kpss = pos_kpss[pos_inds_rot]
                elif angle != 0:
                    for i in range(len(pos_kpss)):
                        pos_kpss[i] = faceutil.trans_points2d(pos_kpss[i], IM)

                # Ensure pos_scores has the correct shape [N, 1] before appending
                if pos_scores.ndim == 1:
                    pos_scores = pos_scores[:, np.newaxis]

                # Check if there are still detections after rotation filtering
                if pos_scores.size > 0:
                    kpss_list.append(pos_kpss)
                    bboxes_list.append(pos_bboxes)
                    scores_list.append(pos_scores)

        det, kpss, score_values = self._filter_detections_gpu(
            scores_list,
            bboxes_list,
            kpss_list,
            img.shape[1],
            img.shape[2],
            det_scale,
            kwargs.get("max_num"),
            has_rotations=len(rotation_angles) > 1,
        )
        if det is None:
            return (
                np.empty((0, 4)),
                np.empty((0, 5, 2)),
                np.empty((0, 5, 2)),
                np.empty((0,)),
            )

        return self._refine_landmarks(img_landmark, det, kpss, score_values, **kwargs)
