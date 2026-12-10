from typing import Dict, List, Any, Optional, Tuple, cast
from collections.abc import Mapping
import math
import threading

import cv2
import numpy
import torch
import torch.nn.functional as F
from torchvision.transforms import v2

from app.helpers.miscellaneous import (
    find_best_target_match,
    is_detected_face_eligible_for_matching,
)
from app.helpers.vr_geometry import vr_rotation_matrix_np
from app.processors.utils import faceutil


class SequentialDetector:
    """
    Handles sequential face detection, ByteTrack tracking, and Temporal EMA smoothing.
    Decoupled from the VideoProcessor for thread safety and maintainability.

    This class manages its own state for temporal smoothing to ensure that continuous
    video frames are processed reliably without relying on the global UI state.
    """

    def __init__(self, main_window):
        """
        Initializes the SequentialDetector.

        Args:
            main_window: The main application window instance.
        """
        self.main_window = main_window

        # State tracking for sequential frames
        self.last_detected_faces: List[Dict[str, Any]] = []
        self._smoothed_kps: Dict[int, numpy.ndarray] = {}
        self._smoothed_dense_kps: Dict[int, numpy.ndarray] = {}
        self._smoothed_dense_kps_203: Dict[int, numpy.ndarray] = {}
        # Temporal state to bridge ArcFace gaps (profiles, occlusions)
        self._temporal_memory: List[Dict[str, Any]] = []
        self._last_frame_embeddings: Optional[Tuple[int, str, List[numpy.ndarray]]] = (
            None
        )
        self._last_frame_face_embeddings: Optional[
            Tuple[str, List[Optional[numpy.ndarray]]]
        ] = None
        # Thread-safe VR perspective-crop landmark EMA smoothing state
        self._vr_kps_ema_lock = threading.Lock()
        self._vr_kps_ema: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._vr_kps_ema_next_id: int = 0

    def reset_state(self) -> None:
        """
        Safely clears all temporal smoothing tracking states and resets the
        underlying ByteTrack tracker. Called when seeking or loading new media.
        """
        self.last_detected_faces.clear()
        self._smoothed_kps.clear()
        self._smoothed_dense_kps.clear()
        self._smoothed_dense_kps_203.clear()

        with self._vr_kps_ema_lock:
            self._vr_kps_ema.clear()
            self._vr_kps_ema_next_id = 0

        # Safely clear the advanced temporal tracking memory
        if hasattr(self, "_temporal_memory"):
            self._temporal_memory.clear()
        else:
            self._temporal_memory = []
        self._last_frame_embeddings = None
        self._last_frame_face_embeddings = None

        if hasattr(self.main_window, "function_worker") and hasattr(
            self.main_window.function_worker, "reset_face_tracker"
        ):
            self.main_window.function_worker.reset_face_tracker()

    @staticmethod
    def _vr_rotation_matrix(rot_theta_deg: float, phi_deg: float) -> numpy.ndarray:
        """Build the 3x3 orthogonal rotation matrix matching Equirec2Perspec_vr."""
        return vr_rotation_matrix_np(rot_theta_deg, phi_deg)

    @classmethod
    def _crop_kps_to_world_rays(
        cls,
        kps_f: numpy.ndarray,
        fov_deg: float,
        crop_size: int,
        rot_theta_deg: float,
        phi_deg: float,
        *,
        rot: Optional[numpy.ndarray] = None,
    ) -> Optional[numpy.ndarray]:
        """Project perspective-crop pixel landmarks (N, 2) onto 3D unit rays in eye world space."""
        w_len = math.tan(math.radians(float(fov_deg) / 2.0))
        if w_len <= 1e-6 or crop_size <= 1:
            return None
        denom = float(crop_size - 1)
        pts = numpy.asarray(kps_f, dtype=numpy.float64)
        ux = (pts[:, 0] / denom) * 2.0 - 1.0
        uy = (pts[:, 1] / denom) * 2.0 - 1.0
        px = ux * w_len
        py = uy * w_len
        ray_cam = numpy.stack((numpy.ones_like(px), px, -py), axis=-1)
        norms = numpy.linalg.norm(ray_cam, axis=-1, keepdims=True)
        ray_cam = ray_cam / numpy.maximum(norms, 1e-9)
        if rot is None:
            rot = cls._vr_rotation_matrix(rot_theta_deg, phi_deg)
        ray_world = ray_cam @ rot.T
        w_norms = numpy.linalg.norm(ray_world, axis=-1, keepdims=True)
        return (ray_world / numpy.maximum(w_norms, 1e-9)).astype(numpy.float32)

    @classmethod
    def _world_rays_to_crop_kps(
        cls,
        rays_world: numpy.ndarray,
        fov_deg: float,
        crop_size: int,
        rot_theta_deg: float,
        phi_deg: float,
        *,
        rot: Optional[numpy.ndarray] = None,
    ) -> Optional[numpy.ndarray]:
        """Project 3D eye-world unit rays (N, 3) back into perspective-crop pixel coords (N, 2)."""
        w_len = math.tan(math.radians(float(fov_deg) / 2.0))
        if w_len <= 1e-6 or crop_size <= 1:
            return None
        denom = float(crop_size - 1)
        if rot is None:
            rot = cls._vr_rotation_matrix(rot_theta_deg, phi_deg)
        ray_cam = numpy.asarray(rays_world, dtype=numpy.float64) @ rot
        if numpy.any(ray_cam[:, 0] <= 1e-4):
            return None
        ux = (ray_cam[:, 1] / ray_cam[:, 0]) / w_len
        uy = (-ray_cam[:, 2] / ray_cam[:, 0]) / w_len
        u = (ux + 1.0) * 0.5 * denom
        v = (uy + 1.0) * 0.5 * denom
        out = numpy.stack((u, v), axis=-1).astype(numpy.float32)
        if not numpy.isfinite(out).all():
            return None
        return out

    def smooth_vr_crop_landmarks(
        self,
        eye_key: str,
        theta: float,
        phi: float,
        kps: numpy.ndarray,
        alpha: float,
        max_ang_dist: float = 10.0,
        *,
        frame_number: Optional[int] = None,
        fov: Optional[float] = None,
        crop_size: Optional[int] = None,
        rot_theta: Optional[float] = None,
    ) -> numpy.ndarray:
        """Apply thread-safe EMA smoothing to VR perspective-crop landmarks.

        When ``fov`` and ``crop_size`` are supplied, landmarks are projected onto
        3D unit rays in eye-world space before EMA blending and projected back into
        the current perspective crop, keeping them invariant to per-frame shifts in
        ``(theta, phi)``, dynamic FOV, and Auto crop resolution.

        When ``frame_number`` is supplied, out-of-order late worker frames
        (``frame_number <= prev_frame``) never overwrite newer track state, and
        large frame jumps (> 5 frames) reset the track cleanly.
        """
        if kps is None or not isinstance(kps, numpy.ndarray) or kps.size == 0:
            return kps

        kps_f = numpy.asarray(kps, dtype=numpy.float32)
        if not numpy.isfinite(kps_f).all() or not numpy.any(kps_f != 0.0):
            return kps

        alpha_f = float(max(0.0, min(1.0, alpha)))
        theta_f = float(theta)
        phi_f = float(phi)
        max_dist_f = float(max_ang_dist)

        use_spherical = (
            fov is not None
            and crop_size is not None
            and int(crop_size) > 1
            and kps_f.ndim == 2
            and kps_f.shape[1] == 2
        )
        rot_theta_f = float(theta_f if rot_theta is None else rot_theta)
        rot_mat: Optional[numpy.ndarray] = None
        cur_rays: Optional[numpy.ndarray] = None
        if use_spherical and fov is not None and crop_size is not None:
            rot_mat = self._vr_rotation_matrix(rot_theta_f, phi_f)
            cur_rays = self._crop_kps_to_world_rays(
                kps_f, float(fov), int(crop_size), rot_theta_f, phi_f, rot=rot_mat
            )
            if cur_rays is None:
                use_spherical = False

        mode = "spherical" if use_spherical else "pixel"
        expected_shape = (
            cur_rays.shape if (use_spherical and cur_rays is not None) else kps_f.shape
        )

        with self._vr_kps_ema_lock:
            best_key: Optional[Tuple[str, int]] = None
            best_dist: float = float("inf")
            best_entry: Optional[Dict[str, Any]] = None

            for key, entry in self._vr_kps_ema.items():
                if key[0] != eye_key:
                    continue
                if entry.get("mode", "pixel") != mode:
                    continue
                # N-C09: Skip tracks already claimed on this exact frame so two nearby
                # faces (<10 deg apart) in the same eye get independent EMA tracks.
                if frame_number is not None and entry.get("frame") == frame_number:
                    continue
                prev_data = entry.get("rays") if use_spherical else entry.get("kps")
                if (
                    not isinstance(prev_data, numpy.ndarray)
                    or prev_data.shape != expected_shape
                    or not numpy.any(prev_data != 0.0)
                ):
                    continue
                # Wrap longitude difference across the +-180 deg seam
                d_theta = ((theta_f - float(entry["theta"]) + 180.0) % 360.0) - 180.0
                dist = math.hypot(d_theta, phi_f - float(entry["phi"]))
                if dist <= max_dist_f and dist < best_dist:
                    best_dist = dist
                    best_key = key
                    best_entry = entry

            if best_key is not None and best_entry is not None:
                prev_frame = best_entry.get("frame")
                if frame_number is not None and prev_frame is not None:
                    if frame_number <= prev_frame:
                        # Out-of-order older worker frame or same-frame UI refresh:
                        # do not corrupt the newer track state.
                        return kps_f.copy()
                    if frame_number - prev_frame > 5:
                        # Seek jump / scene cut: reset track to current observation.
                        new_entry: Dict[str, Any] = {
                            "theta": theta_f,
                            "phi": phi_f,
                            "mode": mode,
                            "frame": frame_number,
                        }
                        if use_spherical and cur_rays is not None:
                            new_entry["rays"] = cur_rays.copy()
                        else:
                            new_entry["kps"] = kps_f.copy()
                        self._vr_kps_ema[best_key] = new_entry
                        return kps_f.copy()

                if (
                    use_spherical
                    and cur_rays is not None
                    and fov is not None
                    and crop_size is not None
                ):
                    prev_rays = best_entry["rays"]
                    blended = alpha_f * cur_rays + (1.0 - alpha_f) * prev_rays
                    b_norms = numpy.linalg.norm(blended, axis=-1, keepdims=True)
                    smoothed_rays = (blended / numpy.maximum(b_norms, 1e-8)).astype(
                        numpy.float32
                    )
                    projected = self._world_rays_to_crop_kps(
                        smoothed_rays,
                        float(fov),
                        int(crop_size),
                        rot_theta_f,
                        phi_f,
                        rot=rot_mat,
                    )
                    if projected is None:
                        self._vr_kps_ema[best_key] = {
                            "theta": theta_f,
                            "phi": phi_f,
                            "mode": "spherical",
                            "rays": cur_rays.copy(),
                            "frame": frame_number,
                        }
                        return kps_f.copy()
                    self._vr_kps_ema[best_key] = {
                        "theta": theta_f,
                        "phi": phi_f,
                        "mode": "spherical",
                        "rays": smoothed_rays.copy(),
                        "frame": frame_number,
                    }
                    return projected

                best_prev_kps = best_entry["kps"]
                smoothed = (alpha_f * kps_f + (1.0 - alpha_f) * best_prev_kps).astype(
                    kps_f.dtype, copy=False
                )
                self._vr_kps_ema[best_key] = {
                    "theta": theta_f,
                    "phi": phi_f,
                    "mode": "pixel",
                    "kps": smoothed.copy(),
                    "frame": frame_number,
                }
                return smoothed

            track_id = self._vr_kps_ema_next_id
            self._vr_kps_ema_next_id += 1
            if len(self._vr_kps_ema) >= 128:
                oldest_key = next(iter(self._vr_kps_ema))
                del self._vr_kps_ema[oldest_key]
            init_entry: Dict[str, Any] = {
                "theta": theta_f,
                "phi": phi_f,
                "mode": mode,
                "frame": frame_number,
            }
            if use_spherical and cur_rays is not None:
                init_entry["rays"] = cur_rays.copy()
            else:
                init_entry["kps"] = kps_f.copy()
            self._vr_kps_ema[(eye_key, track_id)] = init_entry
            return kps_f.copy()

    @torch.no_grad()
    def run(
        self,
        frame_rgb: Optional[numpy.ndarray],
        local_control_for_worker: dict,
        local_params_for_worker: Optional[dict] = None,
        is_master_edit_active: bool = False,
        frame_tensor: Optional[torch.Tensor] = None,
        detector_control_override: Optional[dict] = None,
        frame_number: int = -1,
        target_faces_override: Optional[dict] = None,
    ) -> Tuple[
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
    ]:
        """
        Executes sequential face detection to guarantee flawless Temporal EMA smoothing
        and ByteTrack tracking.

        This function implements a highly optimized "Track-and-Filter" pipeline:
        1. Fast Detection: Extracts only bounding boxes and 5-point landmarks for all faces in the frame.
        2. Early-Filtering: Uses ArcFace recognition to immediately discard faces that do not match the UI target(s).
        3. Heavy Detection: Computes complex 68-point or 203-point landmarks ONLY for the matched targets, saving massive GPU resources in crowd scenes.

        It also includes a rigorous Sanitization Shield to prevent corrupted arrays (NaNs, Inf, bad shapes)
        from crashing downstream worker threads.

        Args:
            frame_rgb (numpy.ndarray): The input frame as an RGB numpy array.
            local_control_for_worker (dict): Dictionary of global UI control parameters.
            local_params_for_worker (Optional[dict]): Dictionary of face-specific parameters.
            is_master_edit_active (bool): Indicates if the master face editor UI toggle is active.
            frame_tensor (Optional[torch.Tensor]): Optional pre-allocated PyTorch tensor for the frame (saves VRAM reallocation).
            detector_control_override (Optional[dict]): Optional override for detector settings.
            frame_number (int): Current frame number (used for debugging and warning logs).

        Returns:
            Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
                Sanitized arrays containing (bboxes, kpss_5, kpss_68, kpss_203).
        """
        control = detector_control_override or local_control_for_worker
        self._last_frame_face_embeddings = None

        # VR180 requires specialized spherical detection performed within the FrameWorker.
        # ManualRotation rotates the frame inside FrameWorkerStandard before detection, so
        # precomputed unrotated bboxes/keypoints would be in the wrong coordinate space.
        if control.get("VR180ModeEnableToggle", False) or control.get(
            "ManualRotationEnableToggle", False
        ):
            return None, None, None, None

        # NOTE: No explicit CUDA stream context is used here.
        # Wrapping detection in torch.cuda.stream(current_stream) caused stream corruption:
        # the feeder thread and FrameWorker pool both share the default CUDA stream, so
        # synchronize() in the feeder stalled ALL pending worker GPU ops, causing cascading
        # CUDA illegal-instruction crashes on TensorRT hardware (PR #176 regression).
        # ONNX Runtime manages its own internal streams; no wrapper is needed.
        use_landmark = control.get("LandmarkDetectToggle", True)
        landmark_mode = control.get("LandmarkDetectModelSelection", "203")
        from_points = control.get("DetectFromPointsToggle", False)

        # Check if advanced UI features are enabled. Features like LivePortrait, FaceEditor,
        # or Makeup strictly require the dense 203-point landmark model to function.
        requires_203 = False
        if local_params_for_worker:
            for face_id, face_params in local_params_for_worker.items():
                if isinstance(face_params, Mapping):
                    is_face_editor_active = is_master_edit_active and face_params.get(
                        "FaceEditorEnableToggle", False
                    )
                    is_expression_active = face_params.get(
                        "FaceExpressionEnableBothToggle", False
                    )
                    is_auto_mouth_active = face_params.get(
                        "AutoMouthExpressionEnableToggle", False
                    )
                    is_makeup_active = is_master_edit_active and (
                        face_params.get("FaceMakeupEnableToggle", False)
                        or face_params.get("HairMakeupEnableToggle", False)
                        or face_params.get("EyeBrowsMakeupEnableToggle", False)
                        or face_params.get("LipsMakeupEnableToggle", False)
                    )

                    if (
                        is_face_editor_active
                        or is_expression_active
                        or is_auto_mouth_active
                        or is_makeup_active
                    ):
                        requires_203 = True
                        break

        # Handle the PyTorch tensor allocation
        device = self.main_window.models_processor.device
        owns_frame_tensor = frame_tensor is None

        # --- Strict Early Exit (No Targets) ---
        # If the user hasn't clicked "Find Faces" yet and doesn't explicitly
        # want to see bounding boxes, skip detection entirely to save VRAM.
        if target_faces_override is not None:
            target_faces = dict(target_faces_override)
        else:
            try:
                target_faces = dict(self.main_window.target_faces)
            except Exception:
                target_faces = {}

        show_bboxes = control.get(
            "ShowAllDetectedFacesBBoxToggle", False
        ) or control.get("ShowByteTrackBBoxToggle", False)

        if len(target_faces) == 0 and not show_bboxes:
            if owns_frame_tensor and frame_tensor is not None:
                del frame_tensor

            # Clear smoothing states since target is lost/non-existent
            self._smoothed_kps.clear()
            self._smoothed_dense_kps.clear()
            self._smoothed_dense_kps_203.clear()

            return (
                numpy.empty((0, 4), dtype=numpy.float32),
                numpy.empty((0, 5, 2), dtype=numpy.float32),
                numpy.empty((0, 68, 2), dtype=numpy.float32),
                numpy.empty((0, 203, 2), dtype=numpy.float32),
            )

        detect_mode = control.get("DetectorModelSelection", "RetinaFace")
        target_det_side = (
            640
            if (
                (use_landmark and landmark_mode == "hrffa")
                or detect_mode not in ("RetinaFace", "SCRFD")
            )
            else 512
        )

        # Avoid uploading full HD/4K frames to GPU just to downscale for detection.
        # When frame_tensor is not pre-supplied and the frame exceeds detector input size,
        # downscale a small copy on CPU for detection and upload only tight face ROIs for
        # ArcFace recognition and dense landmarking.
        # When frame_tensor IS pre-supplied (VRAM decode path), downscale directly in VRAM
        # so detection never runs over a full 4K/8K tensor and zero bytes cross PCIe.
        use_cpu_roi_detection = (
            frame_tensor is None
            and isinstance(frame_rgb, numpy.ndarray)
            and frame_rgb.ndim == 3
            and max(int(frame_rgb.shape[0]), int(frame_rgb.shape[1])) > target_det_side
        )
        use_gpu_downscale_detection = (
            frame_tensor is not None
            and frame_tensor.ndim == 3
            and max(int(frame_tensor.shape[1]), int(frame_tensor.shape[2]))
            > target_det_side
        )
        det_scale_x = 1.0
        det_scale_y = 1.0
        det_tensor: Optional[torch.Tensor] = None

        if use_cpu_roi_detection:
            assert frame_rgb is not None
            orig_h, orig_w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
            pre_scale = target_det_side / float(max(orig_h, orig_w))
            det_w = max(1, int(round(orig_w * pre_scale)))
            det_h = max(1, int(round(orig_h * pre_scale)))
            det_scale_x = det_w / float(orig_w)
            det_scale_y = det_h / float(orig_h)
            det_rgb = cv2.resize(
                frame_rgb, (det_w, det_h), interpolation=cv2.INTER_AREA
            )
            det_tensor = (
                torch.from_numpy(numpy.ascontiguousarray(det_rgb))
                .to(device, non_blocking=True)
                .permute(2, 0, 1)
                .contiguous()
            )
            detect_input_tensor = det_tensor
        elif use_gpu_downscale_detection:
            assert frame_tensor is not None
            orig_h, orig_w = int(frame_tensor.shape[1]), int(frame_tensor.shape[2])
            pre_scale = target_det_side / float(max(orig_h, orig_w))
            det_w = max(1, int(round(orig_w * pre_scale)))
            det_h = max(1, int(round(orig_h * pre_scale)))
            det_scale_x = det_w / float(orig_w)
            det_scale_y = det_h / float(orig_h)
            if frame_tensor.dtype == torch.uint8:
                # Phase 5: uint8 antialiased GPU resize avoids full-frame float32 cast (~400 MB @ 8K)
                det_tensor = v2.functional.resize(
                    frame_tensor, [det_h, det_w], antialias=True
                ).contiguous()
            else:
                det_tensor = (
                    F.interpolate(
                        frame_tensor.unsqueeze(0).float(),
                        size=(det_h, det_w),
                        mode="area",
                    )
                    .squeeze(0)
                    .clamp_(0, 255)
                    .to(torch.uint8)
                    .contiguous()
                )
            detect_input_tensor = det_tensor
        else:
            if frame_tensor is None:
                assert frame_rgb is not None
                frame_tensor = (
                    torch.from_numpy(frame_rgb)
                    .to(device, non_blocking=True)
                    .permute(2, 0, 1)  # Convert [H, W, C] -> [C, H, W]
                )
            detect_input_tensor = frame_tensor

        def _upload_face_roi(rx1: int, ry1: int, rx2: int, ry2: int) -> torch.Tensor:
            assert frame_rgb is not None
            roi_np = numpy.ascontiguousarray(frame_rgb[ry1:ry2, rx1:rx2])
            return (
                torch.from_numpy(roi_np)
                .to(device, non_blocking=True)
                .permute(2, 0, 1)
                .contiguous()
            )

        # --- STEP 1: FAST DETECTION (BBoxes and 5-point landmarks ONLY) ---
        # CRITICAL OPTIMIZATION: Heavy landmark detection (68/203 points) is disabled here
        # to rapidly scan the crowd without burning GPU cycles.
        bboxes, kpss_5, _ = self.main_window.function_worker.run_detect(
            detect_input_tensor,
            detect_mode,
            max_num=int(control.get("MaxFacesToDetectSlider", 20)),
            score=control.get("DetectorScoreSlider", 50) / 100.0,
            input_size=(512, 512),
            use_landmark_detection=False,
            from_points=from_points,
            rotation_angles=[0]
            if not control.get("AutoRotationToggle", False)
            else [0, 90, 180, 270],
            use_mean_eyes=control.get("LandmarkMeanEyesToggle", False),
            control_override=control,
            bypass_bytetrack=False,
        )

        if (
            (use_cpu_roi_detection or use_gpu_downscale_detection)
            and isinstance(bboxes, numpy.ndarray)
            and bboxes.shape[0] > 0
        ):
            bboxes = bboxes.astype(numpy.float32, copy=True)
            kpss_5 = kpss_5.astype(numpy.float32, copy=True)
            bboxes[:, [0, 2]] /= det_scale_x
            bboxes[:, [1, 3]] /= det_scale_y
            kpss_5[:, :, 0] /= det_scale_x
            kpss_5[:, :, 1] /= det_scale_y

        # N-H35: Sanitize NaN/Inf bboxes & kpss_5 BEFORE Step 2 (compute_face_box_roi)
        if isinstance(bboxes, numpy.ndarray) and bboxes.shape[0] > 0:
            finite_mask = numpy.isfinite(bboxes).all(axis=1)
            if isinstance(kpss_5, numpy.ndarray) and kpss_5.shape[0] == bboxes.shape[0]:
                finite_mask = finite_mask & numpy.isfinite(kpss_5).all(axis=(1, 2))
            if not finite_mask.all():
                bboxes = bboxes[finite_mask]
                if isinstance(kpss_5, numpy.ndarray) and kpss_5.shape[0] == len(
                    finite_mask
                ):
                    kpss_5 = kpss_5[finite_mask]

        # --- STEP 2: SMART FILTERING & TRACKING (Hybrid Architecture) ---
        valid_indices: list = []
        temporal_memory_this_frame: list = []

        # Safely copy the target faces dictionary to avoid concurrent access issues from the UI thread.
        if target_faces_override is not None:
            target_faces = dict(target_faces_override)
        else:
            try:
                target_faces = dict(self.main_window.target_faces)
            except Exception:
                target_faces = {}

        rec_model = str(control.get("RecognitionModelSelection", "Inswapper128ArcFace"))
        default_params = dict(self.main_window.default_parameters.data)

        if (
            isinstance(bboxes, numpy.ndarray)
            and bboxes.shape[0] > 0
            and len(target_faces) > 0
        ):
            unverified_current_indices = []
            unverified_embeddings = {}
            all_embeddings_by_idx: Dict[int, numpy.ndarray] = {}

            for i in range(len(kpss_5)):
                current_bbox = bboxes[i]
                current_kps5 = kpss_5[i]

                # 1. Strict Identity Anchor Pass
                recognition_image, recognition_kps = frame_tensor, current_kps5
                if use_cpu_roi_detection and frame_rgb is not None:
                    rx1, ry1, rx2, ry2 = faceutil.compute_face_box_roi(
                        int(frame_rgb.shape[0]),
                        int(frame_rgb.shape[1]),
                        bbox=current_bbox,
                        kps=current_kps5,
                        scale=2.5,
                        min_side=128,
                    )
                    recognition_image = _upload_face_roi(rx1, ry1, rx2, ry2)
                    recognition_kps = current_kps5.astype(numpy.float32, copy=True)
                    recognition_kps[:, 0] -= rx1
                    recognition_kps[:, 1] -= ry1
                try:
                    face_emb, _ = self.main_window.function_worker.run_recognize_direct(
                        recognition_image, recognition_kps, "Auto", rec_model
                    )
                except faceutil.FaceAlignmentError as error:
                    print(
                        f"[WARN] Frame {frame_number}: "
                        f"skipping face {i + 1} during detection: {error}"
                    )
                    continue
                finally:
                    del recognition_image

                # N-H35: Guard against None/empty embedding when ArcFace fails to load
                if (
                    face_emb is None
                    or not isinstance(face_emb, numpy.ndarray)
                    or face_emb.size == 0
                ):
                    continue
                all_embeddings_by_idx[i] = face_emb

                match, _, _ = find_best_target_match(
                    face_emb,
                    self.main_window.function_worker,
                    target_faces,
                    local_params_for_worker or {},
                    default_params,
                    rec_model,
                )

                if match is not None:
                    # Positive ID confirmed
                    valid_indices.append(i)
                    temporal_memory_this_frame.append(
                        {"bbox": current_bbox, "emb": face_emb}
                    )
                else:
                    # Failed UI threshold, queue for temporal rescue
                    unverified_current_indices.append(i)
                    unverified_embeddings[i] = face_emb

            # 2. Temporal Memory Tracking (Rescue Pass via IoU + Frame-to-Frame Continuity)
            if (
                len(unverified_current_indices) > 0
                and hasattr(self, "_temporal_memory")
                and len(self._temporal_memory) > 0
            ):
                # Vectorized Intersect-over-Union (IoU) Calculation using NumPy
                curr_bboxes = bboxes[unverified_current_indices]
                prev_bboxes = numpy.array(
                    [p["bbox"] for p in self._temporal_memory], dtype=numpy.float32
                )

                # Broadcasting to compute intersections
                xA = numpy.maximum(curr_bboxes[:, 0:1], prev_bboxes[:, 0])
                yA = numpy.maximum(curr_bboxes[:, 1:2], prev_bboxes[:, 1])
                xB = numpy.minimum(curr_bboxes[:, 2:3], prev_bboxes[:, 2])
                yB = numpy.minimum(curr_bboxes[:, 3:4], prev_bboxes[:, 3])

                interArea = numpy.maximum(0.0, xB - xA) * numpy.maximum(0.0, yB - yA)
                boxAArea = (curr_bboxes[:, 2] - curr_bboxes[:, 0]) * (
                    curr_bboxes[:, 3] - curr_bboxes[:, 1]
                )
                boxBArea = (prev_bboxes[:, 2] - prev_bboxes[:, 0]) * (
                    prev_bboxes[:, 3] - prev_bboxes[:, 1]
                )

                denominator = boxAArea[:, None] + boxBArea - interArea
                iou_matrix = numpy.where(denominator > 0, interArea / denominator, 0.0)

                rows, cols = numpy.where(iou_matrix > 0.40)
                iou_matches = [
                    (float(iou_matrix[r, c]), unverified_current_indices[r], int(c))
                    for r, c in zip(rows, cols)
                ]

                iou_matches.sort(key=lambda x: x[0], reverse=True)
                used_curr_indices = set()
                used_prev_indices = set()

                for iou, curr_idx, prev_idx in iou_matches:
                    if (
                        curr_idx not in used_curr_indices
                        and prev_idx not in used_prev_indices
                    ):
                        # THE JUMP-CUT SHIELD: Frame-to-Frame Cosine Similarity
                        raw_curr_emb = unverified_embeddings.get(curr_idx)
                        raw_prev_emb = self._temporal_memory[prev_idx].get("emb")
                        if (
                            raw_curr_emb is None
                            or raw_prev_emb is None
                            or getattr(raw_curr_emb, "size", 0) == 0
                            or getattr(raw_prev_emb, "size", 0) == 0
                        ):
                            continue
                        curr_emb = raw_curr_emb.flatten()
                        prev_emb = raw_prev_emb.flatten()

                        # Calculate mathematical distance between Face(t) and Face(t-1)
                        sim = numpy.dot(curr_emb, prev_emb) / (
                            numpy.linalg.norm(curr_emb) * numpy.linalg.norm(prev_emb)
                            + 1e-8
                        )

                        # A continuous physical movement maintains > 0.75 similarity.
                        # A jump cut to a different person drops heavily.
                        if sim > 0.75:
                            valid_indices.append(curr_idx)
                            temporal_memory_this_frame.append(
                                {
                                    "bbox": bboxes[curr_idx],
                                    "emb": unverified_embeddings[curr_idx],
                                }
                            )
                            used_curr_indices.add(curr_idx)
                            used_prev_indices.add(prev_idx)

            # Update the temporal memory for the NEXT frame
            self._temporal_memory = temporal_memory_this_frame
            # N-M16: Cache current-frame embeddings (eligible faces only, >= 20px) so
            # IssueScanner can reuse them without running ArcFace a second time.
            eligible_scan_embs: List[numpy.ndarray] = []
            for idx in valid_indices:
                emb = all_embeddings_by_idx.get(idx)
                if (
                    isinstance(emb, numpy.ndarray)
                    and emb.size > 0
                    and is_detected_face_eligible_for_matching(
                        kpss_5[idx], bboxes[idx], 20
                    )
                ):
                    eligible_scan_embs.append(emb)
            self._last_frame_embeddings = (
                int(frame_number),
                str(rec_model),
                eligible_scan_embs,
            )
            # N-M28: Preserve per-face aligned embeddings so StandardProcessor can reuse
            # them without running ArcFace a second time during playback/recording.
            self._last_frame_face_embeddings = (
                str(rec_model),
                [all_embeddings_by_idx.get(idx) for idx in valid_indices],
            )

        elif isinstance(bboxes, numpy.ndarray) and bboxes.shape[0] > 0:
            # Early Exit for No-Op Heavy Landmark Detection
            force_swap = control.get("ForceSwapToggle", True)
            show_bboxes = bool(
                control.get("ShowAllDetectedFacesBBoxToggle", False)
                or control.get("ShowByteTrackBBoxToggle", False)
            )
            if not force_swap and not requires_203 and not show_bboxes:
                valid_indices = []
                self._temporal_memory = []
            else:
                valid_indices = list(range(len(bboxes)))
                temporal_memory_this_frame = []
                for i in range(len(bboxes)):
                    # If no targets, we must generate dummy embeddings to keep the structure intact
                    dummy_emb = numpy.zeros((512,), dtype=numpy.float32)
                    temporal_memory_this_frame.append(
                        {"bbox": bboxes[i], "emb": dummy_emb}
                    )
                self._temporal_memory = temporal_memory_this_frame

        # Apply the filter to eliminate background extras and non-targets
        filtered_bboxes = (
            bboxes[valid_indices]
            if valid_indices
            else numpy.empty((0, 4), dtype=numpy.float32)
        )
        filtered_kpss_5 = (
            kpss_5[valid_indices]
            if valid_indices
            else numpy.empty((0, 5, 2), dtype=numpy.float32)
        )

        # --- EARLY EXIT OPTIMIZATION ---
        # If the tracking/filtering rejected everyone, skip all heavy computations immediately.
        if len(filtered_bboxes) == 0:
            if owns_frame_tensor and frame_tensor is not None:
                del frame_tensor
            if det_tensor is not None:
                del det_tensor

            # Clear smoothing states since target is lost
            self._smoothed_kps.clear()
            self._smoothed_dense_kps.clear()
            self._smoothed_dense_kps_203.clear()

            return (
                numpy.empty((0, 4), dtype=numpy.float32),
                numpy.empty((0, 5, 2), dtype=numpy.float32),
                numpy.empty((0, 68, 2), dtype=numpy.float32),
                numpy.empty((0, 203, 2), dtype=numpy.float32),
            )

        # --- STEP 3: HEAVY LANDMARK DETECTION (On target faces ONLY) ---
        num_targets = len(filtered_bboxes)

        # DYNAMIC ALLOCATION: Using lists to handle ANY landmark model dimension (5, 68, 98, 203, 478...)
        # and to prevent shape mismatch crashes if dense detection fails for a single face.
        filtered_kpss = []
        filtered_kpss_203 = []

        # 'hrffa' predicts on a whole-head crop, so it needs DEIMv2-Wholebody49 head
        # boxes. Those are a property of the frame, not of the face, so run the head
        # detector once here rather than once per face inside the landmark call.
        head_bboxes = None
        if use_landmark and landmark_mode == "hrffa" and num_targets > 0:
            head_bboxes = self.main_window.function_worker.run_detect_head_bboxes(
                detect_input_tensor
            )
            if (
                (use_cpu_roi_detection or use_gpu_downscale_detection)
                and head_bboxes is not None
                and len(head_bboxes) > 0
            ):
                head_bboxes = numpy.asarray(head_bboxes, dtype=numpy.float32).copy()
                head_bboxes[:, [0, 2]] /= det_scale_x
                head_bboxes[:, [1, 3]] /= det_scale_y

        if det_tensor is not None:
            del det_tensor
            det_tensor = None

        for i in range(num_targets):
            current_bbox = filtered_bboxes[i]
            current_kps5 = filtered_kpss_5[i]

            # Critical fallback: default to 5 points if heavy detection fails
            kps_standard = current_kps5.copy()
            kps_203_local = numpy.zeros((203, 2), dtype=numpy.float32)
            has_valid_203 = False

            if (
                use_cpu_roi_detection
                and frame_rgb is not None
                and (requires_203 or use_landmark)
            ):
                matching_heads = None
                if head_bboxes is not None and len(head_bboxes) > 0:
                    overlaps = (
                        (head_bboxes[:, 2] >= current_bbox[0])
                        & (head_bboxes[:, 0] <= current_bbox[2])
                        & (head_bboxes[:, 3] >= current_bbox[1])
                        & (head_bboxes[:, 1] <= current_bbox[3])
                    )
                    if overlaps.any():
                        matching_heads = head_bboxes[overlaps]

                lm_x1, lm_y1, lm_x2, lm_y2 = faceutil.compute_face_box_roi(
                    int(frame_rgb.shape[0]),
                    int(frame_rgb.shape[1]),
                    bbox=current_bbox,
                    kps=current_kps5,
                    scale=3.0,
                    min_side=128,
                    extra_boxes=matching_heads,
                )
                lm_img = _upload_face_roi(lm_x1, lm_y1, lm_x2, lm_y2)
                lm_bbox = current_bbox.astype(numpy.float32, copy=True)
                lm_bbox[[0, 2]] -= lm_x1
                lm_bbox[[1, 3]] -= lm_y1
                lm_kps5 = current_kps5.astype(numpy.float32, copy=True)
                lm_kps5[:, 0] -= lm_x1
                lm_kps5[:, 1] -= lm_y1
                lm_heads = None
                if matching_heads is not None:
                    lm_heads = matching_heads.copy()
                    lm_heads[:, [0, 2]] -= lm_x1
                    lm_heads[:, [1, 3]] -= lm_y1
            else:
                lm_x1, lm_y1 = 0, 0
                lm_img = frame_tensor
                lm_bbox = current_bbox
                lm_kps5 = current_kps5
                lm_heads = head_bboxes

            # FW-LOGIC-FIX 1: Extract forced 203 landmarks FIRST if required
            if requires_203:
                lm_203_5, lm_203, _ = (
                    self.main_window.function_worker.run_detect_landmark(
                        lm_img,
                        lm_bbox,
                        lm_kps5,
                        detect_mode="203",
                        score=0.5,
                        use_mean_eyes=control.get("LandmarkMeanEyesToggle", False),
                        from_points=True,  # STRICTLY REQUIRED FOR INTERNAL ALIGNMENT
                    )
                )
                if len(lm_203) > 0:
                    kps_203_local = numpy.asarray(lm_203, dtype=numpy.float32).copy()
                    if lm_x1 or lm_y1:
                        kps_203_local[:, 0] += lm_x1
                        kps_203_local[:, 1] += lm_y1
                    has_valid_203 = True
                    # If 203 was extracted for fallback, but the user ALSO selected 203
                    # as their primary UI model, update the Swapper's 5 points immediately.
                    if landmark_mode == "203" and len(lm_203_5) > 0:
                        lm_203_5_shifted = numpy.asarray(
                            lm_203_5, dtype=numpy.float32
                        ).copy()
                        if lm_x1 or lm_y1:
                            lm_203_5_shifted[:, 0] += lm_x1
                            lm_203_5_shifted[:, 1] += lm_y1
                        filtered_kpss_5[i] = lm_203_5_shifted

                filtered_kpss_203.append(kps_203_local)

            # FW-LOGIC-FIX 2: Extract standard dense landmarks (Dynamic Model)
            if use_landmark:
                # OPTIMIZATION: Reuse the 203 landmarks computed above ONLY IF
                # the user explicitly enabled 'from_points' in the UI.
                # This effectively prevents a redundant and costly neural network forward pass.
                if (
                    landmark_mode == "203"
                    and requires_203
                    and has_valid_203
                    and from_points
                ):
                    kps_standard = kps_203_local.copy()
                else:
                    lm_std_5, lm_kpss, _ = (
                        self.main_window.function_worker.run_detect_landmark(
                            lm_img,
                            lm_bbox,
                            lm_kps5,
                            detect_mode=landmark_mode,
                            score=control.get("LandmarkDetectScoreSlider", 50) / 100.0,
                            use_mean_eyes=control.get("LandmarkMeanEyesToggle", False),
                            from_points=from_points,
                            head_bboxes=lm_heads,
                        )
                    )
                    if len(lm_kpss) > 0:
                        kps_standard = numpy.asarray(
                            lm_kpss, dtype=numpy.float32
                        ).copy()
                        if lm_x1 or lm_y1:
                            kps_standard[:, 0] += lm_x1
                            kps_standard[:, 1] += lm_y1
                        if len(lm_std_5) > 0:
                            lm_std_5_shifted = numpy.asarray(
                                lm_std_5, dtype=numpy.float32
                            ).copy()
                            if lm_x1 or lm_y1:
                                lm_std_5_shifted[:, 0] += lm_x1
                                lm_std_5_shifted[:, 1] += lm_y1
                            filtered_kpss_5[i] = lm_std_5_shifted

            if (
                use_cpu_roi_detection
                and frame_rgb is not None
                and (requires_203 or use_landmark)
            ):
                del lm_img

            filtered_kpss.append(kps_standard)

        # Reassign outputs with dynamic casting
        bboxes = filtered_bboxes
        kpss_5 = filtered_kpss_5

        # Safely convert to numpy arrays. We use a try/except to fallback to dtype=object
        # ONLY if the arrays have mixed dimensions (e.g., Face A = 478 points, Face B = 5 points).
        if len(filtered_kpss) > 0:
            try:
                kpss = numpy.array(filtered_kpss, dtype=numpy.float32)
            except Exception:
                kpss = numpy.array(filtered_kpss, dtype=object)
        else:
            kpss = numpy.empty((0, 5, 2), dtype=numpy.float32)

        if requires_203 and len(filtered_kpss_203) > 0:
            try:
                kpss_203 = numpy.array(filtered_kpss_203, dtype=numpy.float32)
            except Exception:
                kpss_203 = numpy.array(filtered_kpss_203, dtype=object)
        else:
            kpss_203 = numpy.empty((0, 203, 2), dtype=numpy.float32)

        # Cleanup VRAM
        if owns_frame_tensor:
            del frame_tensor
            frame_tensor = None

        # --- SANITIZATION SHIELD ---
        # Protects against NaNs and Infs, works flawlessly with dynamic shapes
        if bboxes.shape[0] > 0:
            valid_mask = numpy.isfinite(bboxes).all(axis=1)
            if not valid_mask.all():
                bboxes = bboxes[valid_mask]
                kpss_5 = kpss_5[valid_mask]
                if isinstance(kpss, numpy.ndarray) and kpss.shape[0] == len(valid_mask):
                    kpss = kpss[valid_mask]
                if isinstance(kpss_203, numpy.ndarray) and kpss_203.shape[0] == len(
                    valid_mask
                ):
                    kpss_203 = kpss_203[valid_mask]

        # Update global tracker state for UI bounding box rendering
        detected_for_state = []
        if bboxes.shape[0] > 0:
            for i in range(len(bboxes)):
                detected_for_state.append({"bbox": bboxes[i], "score": 1.0})
        self.last_detected_faces = detected_for_state

        is_smoothing_enabled = control.get("KPSSmoothingEnableToggle", True)

        # --- TEMPORAL EMA SMOOTHING ---
        # Matches faces between current frame and previous frame based on spatial proximity (centroids).
        # Smooths the keypoints using an Exponential Moving Average to eliminate micro-jitter.
        if is_smoothing_enabled:
            if frame_rgb is not None:
                img_h_for_kps, img_w_for_kps = (
                    int(frame_rgb.shape[0]),
                    int(frame_rgb.shape[1]),
                )
            elif frame_tensor is not None:
                img_h_for_kps, img_w_for_kps = (
                    int(frame_tensor.shape[1]),
                    int(frame_tensor.shape[2]),
                )
            else:
                img_h_for_kps, img_w_for_kps = 0, 0

            if isinstance(kpss_5, numpy.ndarray) and kpss_5.shape[0] > 0:
                kpss_5 = kpss_5.copy()
                n_faces = kpss_5.shape[0]

                new_smoothed_kps = {}
                new_smoothed_dense_kps = {}
                new_smoothed_dense_kps_203 = {}

                valid_kpss = cast(numpy.ndarray, kpss)
                valid_kpss_203 = cast(numpy.ndarray, kpss_203)

                dense_kps_count = (
                    int(kpss.shape[0]) if isinstance(kpss, numpy.ndarray) else 0
                )
                has_dense_kps = dense_kps_count > 0
                if has_dense_kps:
                    valid_kpss = valid_kpss.copy()
                    kpss = valid_kpss

                dense_kps_203_count = (
                    int(kpss_203.shape[0]) if isinstance(kpss_203, numpy.ndarray) else 0
                )
                has_dense_kps_203 = dense_kps_203_count > 0
                if has_dense_kps_203:
                    valid_kpss_203 = valid_kpss_203.copy()
                    kpss_203 = valid_kpss_203

                # Log warnings if array lengths misalign (guards against indexing errors below)
                if has_dense_kps and dense_kps_count != n_faces:
                    print(
                        f"[WARN] Dense KPS count mismatch on frame {frame_number}: kpss_5={n_faces}, dense_kps={dense_kps_count}. Skipping dense smoothing for missing faces."
                    )
                if has_dense_kps_203 and dense_kps_203_count != n_faces:
                    print(
                        f"[WARN] Dense KPS_203 count mismatch on frame {frame_number}: kpss_5={n_faces}, dense_kps_203={dense_kps_203_count}. Skipping dense 203 smoothing for missing faces."
                    )

                for _i in range(n_faces):
                    _raw = kpss_5[_i]
                    dense_kps_available = has_dense_kps and _i < dense_kps_count
                    dense_kps_203_available = (
                        has_dense_kps_203 and _i < dense_kps_203_count
                    )

                    # Skip smoothing if data is malformed
                    if (
                        _raw is None
                        or _raw.size == 0
                        or numpy.any(numpy.isnan(_raw))
                        or numpy.any(numpy.isinf(_raw))
                    ):
                        continue

                    _centroid_raw = numpy.mean(_raw, axis=0)
                    _best_match_key = None
                    _min_dist = float("inf")

                    # Calculate a dynamic tolerance threshold based on face size
                    _face_w = bboxes[_i][2] - bboxes[_i][0]
                    _face_h = bboxes[_i][3] - bboxes[_i][1]
                    _adaptive_threshold = max(30.0, max(_face_w, _face_h) * 0.4)

                    # Find the corresponding face in the previous frame
                    for _k, _prev_kps in self._smoothed_kps.items():
                        _centroid_prev = numpy.mean(_prev_kps, axis=0)
                        _dist = numpy.linalg.norm(_centroid_raw - _centroid_prev)

                        if _dist < _adaptive_threshold and _dist < _min_dist:
                            _min_dist = float(_dist)
                            _best_match_key = _k

                    # N-H35: If any 5-pt keypoint touches out-of-frame bounds, skip EMA
                    # update for this frame while preserving the existing track state.
                    if (
                        img_w_for_kps > 0
                        and img_h_for_kps > 0
                        and (
                            numpy.any(_raw[:, 0] < 0)
                            or numpy.any(_raw[:, 0] >= img_w_for_kps)
                            or numpy.any(_raw[:, 1] < 0)
                            or numpy.any(_raw[:, 1] >= img_h_for_kps)
                        )
                    ):
                        if _best_match_key is not None:
                            new_smoothed_kps[_i] = self._smoothed_kps.pop(
                                _best_match_key
                            )
                            if _best_match_key in self._smoothed_dense_kps:
                                new_smoothed_dense_kps[_i] = (
                                    self._smoothed_dense_kps.pop(_best_match_key)
                                )
                            if _best_match_key in self._smoothed_dense_kps_203:
                                new_smoothed_dense_kps_203[_i] = (
                                    self._smoothed_dense_kps_203.pop(_best_match_key)
                                )
                        continue

                    # If a match is found, apply Exponential Moving Average (EMA)
                    if _best_match_key is not None:
                        base_alpha = control.get("KPSEmaAlphaSlider", 35) / 100.0

                        # Dynamic Alpha: Increase responsiveness (less smoothing) during fast movement
                        movement_factor = min(1.0, _min_dist / 15.0)
                        dynamic_alpha = base_alpha + movement_factor * (
                            1.0 - base_alpha
                        )

                        new_smoothed_kps[_i] = (
                            dynamic_alpha * _raw
                            + (1.0 - dynamic_alpha)
                            * self._smoothed_kps[_best_match_key]
                        )
                        del self._smoothed_kps[_best_match_key]

                        if dense_kps_available:
                            dense_is_finite = (
                                isinstance(valid_kpss[_i], numpy.ndarray)
                                and valid_kpss[_i].size > 0
                                and numpy.isfinite(valid_kpss[_i]).all()
                            )
                            if dense_is_finite:
                                if (
                                    _best_match_key in self._smoothed_dense_kps
                                    and self._smoothed_dense_kps[_best_match_key].shape
                                    == valid_kpss[_i].shape
                                ):
                                    new_smoothed_dense_kps[_i] = (
                                        dynamic_alpha * valid_kpss[_i]
                                        + (1.0 - dynamic_alpha)
                                        * self._smoothed_dense_kps[_best_match_key]
                                    )
                                    del self._smoothed_dense_kps[_best_match_key]
                                else:
                                    self._smoothed_dense_kps.pop(_best_match_key, None)
                                    new_smoothed_dense_kps[_i] = valid_kpss[_i].copy()
                            elif (
                                _best_match_key in self._smoothed_dense_kps
                                and self._smoothed_dense_kps[_best_match_key].shape
                                == valid_kpss[_i].shape
                            ):
                                new_smoothed_dense_kps[_i] = (
                                    self._smoothed_dense_kps.pop(_best_match_key)
                                )

                        if has_dense_kps_203:
                            if dense_kps_203_available:
                                is_valid_203 = (
                                    isinstance(valid_kpss_203[_i], numpy.ndarray)
                                    and valid_kpss_203[_i].size > 0
                                    and numpy.isfinite(valid_kpss_203[_i]).all()
                                    and not numpy.all(valid_kpss_203[_i] == 0)
                                )
                                if is_valid_203:
                                    if (
                                        _best_match_key in self._smoothed_dense_kps_203
                                        and self._smoothed_dense_kps_203[
                                            _best_match_key
                                        ].shape
                                        == valid_kpss_203[_i].shape
                                    ):
                                        new_smoothed_dense_kps_203[_i] = (
                                            dynamic_alpha * valid_kpss_203[_i]
                                            + (1.0 - dynamic_alpha)
                                            * self._smoothed_dense_kps_203[
                                                _best_match_key
                                            ]
                                        )
                                        del self._smoothed_dense_kps_203[
                                            _best_match_key
                                        ]
                                    else:
                                        self._smoothed_dense_kps_203.pop(
                                            _best_match_key, None
                                        )
                                        new_smoothed_dense_kps_203[_i] = valid_kpss_203[
                                            _i
                                        ].copy()
                                else:
                                    # Fallback: Carry over previous 203 points if current ones are zeroes/non-finite
                                    if _best_match_key in self._smoothed_dense_kps_203:
                                        new_smoothed_dense_kps_203[_i] = (
                                            self._smoothed_dense_kps_203[
                                                _best_match_key
                                            ].copy()
                                        )
                                        valid_kpss_203[_i] = new_smoothed_dense_kps_203[
                                            _i
                                        ]

                    # No previous face found (new face entering frame), initialize state
                    else:
                        new_smoothed_kps[_i] = _raw.copy()
                        if (
                            dense_kps_available
                            and isinstance(valid_kpss[_i], numpy.ndarray)
                            and valid_kpss[_i].size > 0
                            and numpy.isfinite(valid_kpss[_i]).all()
                        ):
                            new_smoothed_dense_kps[_i] = valid_kpss[_i].copy()
                        if has_dense_kps_203:
                            if (
                                dense_kps_203_available
                                and isinstance(valid_kpss_203[_i], numpy.ndarray)
                                and valid_kpss_203[_i].size > 0
                                and numpy.isfinite(valid_kpss_203[_i]).all()
                                and not numpy.all(valid_kpss_203[_i] == 0)
                            ):
                                new_smoothed_dense_kps_203[_i] = valid_kpss_203[
                                    _i
                                ].copy()

                    # Write back the smoothed coordinates to the result arrays
                    kpss_5[_i] = new_smoothed_kps[_i]
                    if dense_kps_available and _i in new_smoothed_dense_kps:
                        valid_kpss[_i] = new_smoothed_dense_kps[_i]
                    if has_dense_kps_203:
                        if dense_kps_203_available and _i in new_smoothed_dense_kps_203:
                            valid_kpss_203[_i] = new_smoothed_dense_kps_203[_i]

                # Update state for the next frame
                self._smoothed_kps = new_smoothed_kps
                self._smoothed_dense_kps = new_smoothed_dense_kps
                self._smoothed_dense_kps_203 = new_smoothed_dense_kps_203

        # Clear state if smoothing is disabled to prevent stale data buildup
        else:
            self._smoothed_kps.clear()
            self._smoothed_dense_kps.clear()
            self._smoothed_dense_kps_203.clear()

        return bboxes, kpss_5, kpss, kpss_203
