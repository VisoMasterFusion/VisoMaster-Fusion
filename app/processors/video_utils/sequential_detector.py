import contextlib
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, TypeAlias, cast
from collections.abc import Generator, Iterator, Mapping
import math
import threading

import cv2
import numpy
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
from torchvision.transforms import v2

from app.processors.video_utils.detection_prefetch import (
    DetectionsAhead,
    settings_key,
)
from app.helpers.miscellaneous import (
    ParametersDict,
    assign_faces_to_targets,
    find_best_target_match,
    is_detected_face_eligible_for_matching,
    resolve_detector_input_size,
)
from app.helpers.vr_geometry import vr_rotation_matrix_np
from app.processors.step_times import TRACKING, step_times
from app.processors.utils import faceutil

# Sentinel reference so unit tests that monkeypatch ``sequential_detector.find_best_target_match``
# continue to be honoured seamlessly while production runs optimal Hungarian matching.
_DEFAULT_FIND_BEST_TARGET_MATCH = find_best_target_match


@dataclass(slots=True)
class FrameDetections:
    """Typed detection bundle returned by ``SequentialDetector.run_bundle``."""

    bboxes: Optional[numpy.ndarray]
    kpss_5: Optional[numpy.ndarray]
    kpss: Optional[numpy.ndarray]
    kpss_203: Optional[numpy.ndarray]
    embeddings: Optional[Tuple[str, List[Optional[numpy.ndarray]]]] = None
    face_metadata: List[Dict[str, Any]] = field(default_factory=list)
    head_bboxes: Optional[numpy.ndarray] = None
    all_detected_bboxes: Optional[numpy.ndarray] = None
    all_detected_kpss_5: Optional[numpy.ndarray] = None

    def as_legacy_tuple(
        self,
    ) -> Tuple[
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
    ]:
        return (self.bboxes, self.kpss_5, self.kpss, self.kpss_203)


# What ``_bundle_steps`` returns: a function that stops between its steps.
BundleSteps: TypeAlias = Generator[None, None, "Optional[FrameDetections]"]


class SequentialDetector:
    """
    Handles sequential face detection, ByteTrack tracking, and Temporal EMA smoothing.
    Decoupled from the VideoProcessor for thread safety and maintainability.

    This class manages its own state for temporal smoothing to ensure that continuous
    video frames are processed reliably without relying on the global UI state.
    """

    _KPS_TRACK_TTL: int = 5
    _MAX_203_MISS_FRAMES: int = 3
    _VR_HISTORY_MAX: int = 8
    # LivePortrait 203 non-rigid expression landmark mask (eyes 0..47, 197, 198; lips 48..107)
    _EXPR_203_INDICES: Tuple[int, ...] = tuple(range(0, 108)) + (197, 198)

    @staticmethod
    def _face_params_require_203(
        face_params: Mapping[str, Any], is_master_edit_active: bool
    ) -> bool:
        """Return True if *face_params* requires pre-swap 203-point landmarks.

        Includes Expression Restorer, AutoMouth (when not Face Parser Only),
        and Makeup (when master edit is active).
        Excludes FaceEditorEnableToggle-only (runs 203 landmark detection on the
        post-swap GPU 512x512 crop in parallel FrameWorker threads) and
        IrisColorEnableToggle-only (runs FaceLandmark478 on the finalized
        post-swap 256x256 crop).
        """
        is_expression_active = bool(
            face_params.get("FaceExpressionEnableBothToggle", False)
        )
        is_auto_mouth_active = bool(
            face_params.get("AutoMouthExpressionEnableToggle", False)
            and face_params.get("AutoMouthRestoreModeSelection", "")
            != "Face Parser Only"
        )
        is_makeup_active = bool(
            is_master_edit_active
            and (
                face_params.get("FaceMakeupEnableToggle", False)
                or face_params.get("HairMakeupEnableToggle", False)
                or face_params.get("EyeBrowsMakeupEnableToggle", False)
                or face_params.get("LipsMakeupEnableToggle", False)
            )
        )
        return is_expression_active or is_auto_mouth_active or is_makeup_active

    def __init__(self, main_window):
        """
        Initializes the SequentialDetector.

        Args:
            main_window: The main application window instance.
        """
        self.main_window = main_window

        # State tracking for sequential frames
        self.last_detected_faces: List[Dict[str, Any]] = []
        self._smoothed_kps: Dict[Any, numpy.ndarray] = {}
        self._smoothed_dense_kps: Dict[Any, numpy.ndarray] = {}
        self._smoothed_dense_kps_203: Dict[Any, numpy.ndarray] = {}
        self._dense_kps_203_misses: Dict[Any, int] = {}
        self._smoothed_track_missed: Dict[Any, int] = {}
        self._last_rotation_key: Optional[Tuple[bool, int]] = None
        self._last_smoothing_config: Optional[Tuple[Any, ...]] = None
        # Temporal state to bridge ArcFace gaps (profiles, occlusions)
        self._temporal_memory: List[Dict[str, Any]] = []
        # Per-track identity lock & hysteresis state (keyed by ByteTrack or local track ID)
        self._track_identity_memory: Dict[int, Dict[str, Any]] = {}
        # Use strictly negative local fallback IDs (-1, -2, ...) so they can never
        # collide with positive ByteTrack track IDs (1, 2, ...).
        self._next_local_track_id: int = -1
        self._last_local_track_bboxes: Dict[int, numpy.ndarray] = {}
        self._last_frame_embeddings: Optional[Tuple[int, str, List[numpy.ndarray]]] = (
            None
        )
        self._last_frame_face_embeddings: Optional[
            Tuple[str, List[Optional[numpy.ndarray]]]
        ] = None
        self._last_frame_face_metadata: List[Dict[str, Any]] = []
        self._last_frame_head_bboxes: Optional[numpy.ndarray] = None
        # Thread-safe VR perspective-crop landmark EMA smoothing state
        self._vr_kps_ema_lock = threading.Lock()
        self._vr_kps_ema: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._vr_kps_ema_next_id: int = 0
        # Serializes stateful run_bundle() against GUI-thread reset_state() calls
        # without ever blocking the GUI thread on GPU inference.
        self._run_lock = threading.RLock()
        self._pending_reset = threading.Event()
        self._resets = 0
        # What was known before each of the last frames of playback, see remember_frame
        self._frame_memory: Dict[Tuple[Any, int], Tuple[Any, Dict[str, Any]]] = {}
        # The state of the face tracker to start from. None: the tracker of playback.
        self._own_tracking: Optional[Dict[str, Any]] = None

    # What the last step of run_bundle() carries over from one frame to the next
    SMOOTHING_STATE = (
        "_smoothed_kps",
        "_smoothed_dense_kps",
        "_smoothed_dense_kps_203",
        "_dense_kps_203_misses",
        "_smoothed_track_missed",
    )
    # What its first step carries over
    TRACKING_STATE = (
        "_last_rotation_key",
        "_last_smoothing_config",
        "_temporal_memory",
        "_track_identity_memory",
        "_next_local_track_id",
        "_last_local_track_bboxes",
    )
    # Playback searches faces ahead of the frame on screen
    _FRAME_MEMORY_SIZE = 128
    # What is carried over cannot be used any more once one of these has changed
    _MEMORY_SETTINGS = (
        "FaceTrackingEnableToggle",
        "ByteTrackTrackThreshSlider",
        "ByteTrackMatchThreshSlider",
        "ByteTrackTrackBufferSlider",
        "RecognitionModelSelection",
        "GlobalInputResizeToggle",
        "GlobalInputResizeSizeSelection",
    )

    def _memory_made_with(self, control: Mapping[str, Any]) -> Tuple[Any, ...]:
        settings = tuple(control.get(name) for name in self._MEMORY_SETTINGS)
        return settings, tuple(self.main_window.target_faces)

    def remember_frame(
        self,
        media: Any,
        frame_number: int,
        control: Mapping[str, Any],
        names: Tuple[str, ...] = TRACKING_STATE + SMOOTHING_STATE,
    ) -> None:
        """Keep what is known before ``run_bundle`` for this frame.

        Playback keeps a hidden face for a few frames thanks to the previous ones.
        A frame searched again on pause needs the same memory to show the same swap.
        Nothing is kept during a recording: with a limit of frames per second, its
        frames do not have the same numbers as in the video.
        When several frames are searched at the same time, each step has its ``names``.
        """
        memory = self._frame_memory
        player = self.main_window.video_processor
        made_with = self._memory_made_with(control)
        with self._run_lock:
            if self._pending_reset.is_set():
                self._pending_reset.clear()
                self._apply_reset_locked()
            if player.recording or player.is_processing_segments:
                return
            known = {name: copy.deepcopy(getattr(self, name)) for name in names}
            before = memory.pop((media, frame_number), None)
            if names == self.SMOOTHING_STATE:
                if before is None or before[0] != made_with:
                    return  # Half of what this frame needs is of no use
                known = {**before[1], **known}
            else:
                worker = self.main_window.function_worker
                known["_own_tracking"] = worker.copy_face_tracking()
            memory[(media, frame_number)] = (made_with, known)
            while len(memory) > self._FRAME_MEMORY_SIZE:
                del memory[next(iter(memory))]

    def recall_frame(
        self,
        playback: "SequentialDetector",
        media: Any,
        frame_number: int,
        control: Mapping[str, Any],
    ) -> None:
        """Start from what ``playback`` knew before this frame, if it was there.

        The tracker of playback is not used any more: refreshing the same frame must
        not change it.
        """
        self._own_tracking = {}
        made_with, known = playback._frame_memory.get((media, frame_number), (None, {}))
        if made_with != self._memory_made_with(control):
            return
        for name, value in known.items():
            setattr(self, name, copy.deepcopy(value))

    def _apply_reset_locked(self) -> None:
        """Clear all temporal smoothing/tracking state. Caller MUST hold ``self._run_lock``."""
        self._resets += 1
        self.last_detected_faces.clear()
        self._smoothed_kps.clear()
        self._smoothed_dense_kps.clear()
        self._smoothed_dense_kps_203.clear()
        self._dense_kps_203_misses.clear()
        self._smoothed_track_missed.clear()
        self._last_rotation_key = None
        self._last_smoothing_config = None

        with self._vr_kps_ema_lock:
            self._vr_kps_ema.clear()
            self._vr_kps_ema_next_id = 0

        # Safely clear the advanced temporal tracking memory
        if hasattr(self, "_temporal_memory"):
            self._temporal_memory.clear()
        else:
            self._temporal_memory = []
        self._track_identity_memory.clear()
        self._next_local_track_id = -1
        self._last_local_track_bboxes.clear()
        self._last_frame_embeddings = None
        self._last_frame_face_embeddings = None
        self._last_frame_face_metadata = []
        self._last_frame_head_bboxes = None

        if self._own_tracking is not None:
            self._own_tracking = {}  # the tracker of playback is left alone
        elif hasattr(self.main_window, "function_worker") and hasattr(
            self.main_window.function_worker, "reset_face_tracker"
        ):
            self.main_window.function_worker.reset_face_tracker()

    def reset_state(self) -> None:
        """
        Safely clears all temporal smoothing tracking states and resets the
        underlying ByteTrack tracker. Called when seeking, loading new media,
        or changing detector/landmark settings (potentially from the GUI thread
        while ``run_bundle`` is active on the Feeder thread).
        """
        with self._vr_kps_ema_lock:
            self._vr_kps_ema.clear()
            self._vr_kps_ema_next_id = 0

        self._pending_reset.set()
        if self._run_lock.acquire(blocking=False):
            try:
                self._pending_reset.clear()
                self._apply_reset_locked()
            finally:
                self._run_lock.release()

    def snapshot_tracking_state(self) -> Dict[str, Any]:
        """Snapshot per-track identity and metadata state for offline scans."""
        return {
            "track_identity_memory": copy.deepcopy(self._track_identity_memory),
            "next_local_track_id": int(self._next_local_track_id),
            "last_local_track_bboxes": copy.deepcopy(self._last_local_track_bboxes),
            "last_frame_face_metadata": copy.deepcopy(self._last_frame_face_metadata),
            "smoothed_track_missed": copy.deepcopy(self._smoothed_track_missed),
            "dense_kps_203_misses": copy.deepcopy(self._dense_kps_203_misses),
            "last_rotation_key": self._last_rotation_key,
            "last_smoothing_config": self._last_smoothing_config,
            "last_frame_head_bboxes": (
                self._last_frame_head_bboxes.copy()
                if isinstance(self._last_frame_head_bboxes, numpy.ndarray)
                else self._last_frame_head_bboxes
            ),
        }

    def restore_tracking_state(self, snapshot: Mapping[str, Any]) -> None:
        """Restore per-track identity and metadata state captured before an offline scan."""
        self._track_identity_memory = copy.deepcopy(
            dict(snapshot.get("track_identity_memory", {}))
        )
        self._next_local_track_id = int(snapshot.get("next_local_track_id", -1))
        self._last_local_track_bboxes = copy.deepcopy(
            dict(snapshot.get("last_local_track_bboxes", {}))
        )
        self._last_frame_face_metadata = copy.deepcopy(
            list(snapshot.get("last_frame_face_metadata", []))
        )
        if "smoothed_track_missed" in snapshot:
            self._smoothed_track_missed = copy.deepcopy(
                dict(snapshot.get("smoothed_track_missed", {}))
            )
        if "dense_kps_203_misses" in snapshot:
            self._dense_kps_203_misses = copy.deepcopy(
                dict(snapshot.get("dense_kps_203_misses", {}))
            )
        if "last_rotation_key" in snapshot:
            self._last_rotation_key = snapshot.get("last_rotation_key")
        if "last_smoothing_config" in snapshot:
            self._last_smoothing_config = snapshot.get("last_smoothing_config")
        if "last_frame_head_bboxes" in snapshot:
            hb = snapshot.get("last_frame_head_bboxes")
            self._last_frame_head_bboxes = (
                hb.copy() if isinstance(hb, numpy.ndarray) else hb
            )

    @staticmethod
    def _bbox_iou(box_a: numpy.ndarray, box_b: numpy.ndarray) -> float:
        x1 = max(float(box_a[0]), float(box_b[0]))
        y1 = max(float(box_a[1]), float(box_b[1]))
        x2 = min(float(box_a[2]), float(box_b[2]))
        y2 = min(float(box_a[3]), float(box_b[3]))
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
            0.0, float(box_a[3]) - float(box_a[1])
        )
        area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
            0.0, float(box_b[3]) - float(box_b[1])
        )
        denom = area_a + area_b - inter
        return inter / denom if denom > 0.0 else 0.0

    def _resolve_face_track_ids(
        self,
        bboxes: numpy.ndarray,
        bytetrack_ids: Optional[List[Optional[int]]] = None,
    ) -> List[int]:
        """Return a stable per-face integer track ID list aligned with ``bboxes``.

        Uses ByteTrack IDs whenever ByteTrack produced valid IDs for this frame;
        otherwise performs 1-to-1 Hungarian IoU association against the previous
        frame's bboxes so track identity locking and track-keyed EMA work even
        when ByteTrack is turned off.
        """
        num_faces = int(bboxes.shape[0]) if isinstance(bboxes, numpy.ndarray) else 0
        if num_faces == 0:
            self._last_local_track_bboxes.clear()
            return []

        has_valid_bt_ids = (
            bytetrack_ids is not None
            and len(bytetrack_ids) == num_faces
            and any(tid is not None for tid in bytetrack_ids)
        )
        if has_valid_bt_ids and bytetrack_ids is not None:
            resolved: List[int] = []
            new_local_map: Dict[int, numpy.ndarray] = {}
            for idx, tid in enumerate(bytetrack_ids):
                if tid is not None:
                    assigned_id = int(tid)
                else:
                    assigned_id = self._next_local_track_id
                    self._next_local_track_id -= 1
                resolved.append(assigned_id)
                new_local_map[assigned_id] = bboxes[idx].copy()
            self._last_local_track_bboxes = new_local_map
            return resolved

        prev_ids = list(self._last_local_track_bboxes.keys())
        assigned_ids: List[Optional[int]] = [None] * num_faces
        if prev_ids:
            cost_matrix = numpy.ones((num_faces, len(prev_ids)), dtype=numpy.float64)
            for curr_i in range(num_faces):
                for prev_j, prev_tid in enumerate(prev_ids):
                    cost_matrix[curr_i, prev_j] = 1.0 - self._bbox_iou(
                        bboxes[curr_i], self._last_local_track_bboxes[prev_tid]
                    )
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for curr_i, prev_j in zip(row_ind, col_ind):
                matched_iou = 1.0 - float(cost_matrix[curr_i, prev_j])
                if matched_iou >= 0.30:
                    assigned_ids[int(curr_i)] = int(prev_ids[int(prev_j)])

        final_ids: List[int] = []
        new_local_map = {}
        for idx in range(num_faces):
            tid = assigned_ids[idx]
            if tid is None:
                tid = self._next_local_track_id
                self._next_local_track_id -= 1
            final_ids.append(tid)
            new_local_map[tid] = bboxes[idx].copy()
        self._last_local_track_bboxes = new_local_map
        return final_ids

    @staticmethod
    def _targets_have_embeddings(
        target_faces: Mapping[object, Any],
        recognition_model: str,
    ) -> bool:
        for target_face in target_faces.values():
            if isinstance(target_face, Mapping):
                embs_by_model = target_face.get("embeddings_by_model") or {}
                if (
                    isinstance(embs_by_model, Mapping)
                    and embs_by_model.get(recognition_model) is not None
                ):
                    return True
            else:
                get_emb = getattr(target_face, "get_embedding", None)
                if callable(get_emb):
                    emb = get_emb(recognition_model)
                    if isinstance(emb, numpy.ndarray) and emb.size > 0:
                        return True
        return False

    @staticmethod
    def _target_id_str(target_face: Any) -> Optional[str]:
        if target_face is None:
            return None
        if isinstance(target_face, Mapping):
            fid = target_face.get("face_id")
            return str(fid) if fid is not None else None
        fid = getattr(target_face, "face_id", None)
        return str(fid) if fid is not None else None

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
        max_ang_dist: float = 6.0,
        *,
        frame_number: Optional[int] = None,
        fov: Optional[float] = None,
        crop_size: Optional[int] = None,
        rot_theta: Optional[float] = None,
        identity_key: Optional[str] = None,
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
                if identity_key is not None and entry.get("identity_key") not in (
                    None,
                    identity_key,
                ):
                    continue
                # N-C09: Skip tracks already claimed on this exact frame (either at head
                # or recorded in out-of-order history) so two nearby faces in the same
                # eye get independent EMA tracks.
                if frame_number is not None and (
                    entry.get("frame") == frame_number
                    or any(hf == frame_number for hf, _ in (entry.get("history") or ()))
                ):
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
                history: List[Tuple[int, numpy.ndarray]] = list(
                    best_entry.get("history") or []
                )
                eff_identity = (
                    identity_key
                    if identity_key is not None
                    else best_entry.get("identity_key")
                )

                def _record_history(
                    hist_list: List[Tuple[int, numpy.ndarray]],
                    fnum: Optional[int],
                    data_arr: numpy.ndarray,
                ) -> List[Tuple[int, numpy.ndarray]]:
                    if fnum is None:
                        return hist_list
                    updated = [(hf, hd) for hf, hd in hist_list if hf != fnum]
                    updated.append((int(fnum), data_arr.copy()))
                    updated.sort(key=lambda item: item[0])
                    if len(updated) > self._VR_HISTORY_MAX:
                        updated = updated[-self._VR_HISTORY_MAX :]
                    return updated

                if kps_f.shape == (203, 2):
                    alpha_blend: Any = numpy.full(
                        (203, 1), alpha_f, dtype=numpy.float32
                    )
                    alpha_blend[list(self._EXPR_203_INDICES)] = min(
                        1.0, max(alpha_f * 1.8, 0.65)
                    )
                else:
                    alpha_blend = alpha_f

                if frame_number is not None and prev_frame is not None:
                    if frame_number <= prev_frame:
                        # Out-of-order late worker frame: look up its true chronological
                        # predecessor in the bounded track history so late frames still
                        # receive causal EMA smoothing without mutating the newer head.
                        pred_data: Optional[numpy.ndarray] = None
                        for hf, hd in reversed(history):
                            if hf < frame_number and (frame_number - hf) <= 5:
                                pred_data = hd
                                break
                        if pred_data is None:
                            seed_data = (
                                cur_rays
                                if (use_spherical and cur_rays is not None)
                                else kps_f
                            )
                            best_entry["history"] = _record_history(
                                history, frame_number, seed_data
                            )
                            return kps_f.copy()
                        if (
                            use_spherical
                            and cur_rays is not None
                            and fov is not None
                            and crop_size is not None
                        ):
                            blended = (
                                alpha_blend * cur_rays + (1.0 - alpha_blend) * pred_data
                            )
                            b_norms = numpy.linalg.norm(blended, axis=-1, keepdims=True)
                            smoothed_rays = (
                                blended / numpy.maximum(b_norms, 1e-8)
                            ).astype(numpy.float32)
                            projected = self._world_rays_to_crop_kps(
                                smoothed_rays,
                                float(fov),
                                int(crop_size),
                                rot_theta_f,
                                phi_f,
                                rot=rot_mat,
                            )
                            if projected is None:
                                return kps_f.copy()
                            best_entry["history"] = _record_history(
                                history, frame_number, smoothed_rays
                            )
                            return projected
                        smoothed_late = (
                            alpha_blend * kps_f + (1.0 - alpha_blend) * pred_data
                        ).astype(kps_f.dtype, copy=False)
                        best_entry["history"] = _record_history(
                            history, frame_number, smoothed_late
                        )
                        return smoothed_late

                    if frame_number - prev_frame > 5:
                        # Seek jump / scene cut: reset track to current observation.
                        new_entry: Dict[str, Any] = {
                            "theta": theta_f,
                            "phi": phi_f,
                            "mode": mode,
                            "frame": frame_number,
                            "identity_key": eff_identity,
                        }
                        if use_spherical and cur_rays is not None:
                            new_entry["rays"] = cur_rays.copy()
                            new_entry["history"] = _record_history(
                                [], frame_number, cur_rays
                            )
                        else:
                            new_entry["kps"] = kps_f.copy()
                            new_entry["history"] = _record_history(
                                [], frame_number, kps_f
                            )
                        self._vr_kps_ema[best_key] = new_entry
                        return kps_f.copy()

                if (
                    use_spherical
                    and cur_rays is not None
                    and fov is not None
                    and crop_size is not None
                ):
                    prev_rays = best_entry["rays"]
                    blended = alpha_blend * cur_rays + (1.0 - alpha_blend) * prev_rays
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
                            "identity_key": eff_identity,
                            "history": _record_history(history, frame_number, cur_rays),
                        }
                        return kps_f.copy()
                    self._vr_kps_ema[best_key] = {
                        "theta": theta_f,
                        "phi": phi_f,
                        "mode": "spherical",
                        "rays": smoothed_rays.copy(),
                        "frame": frame_number,
                        "identity_key": eff_identity,
                        "history": _record_history(
                            history, frame_number, smoothed_rays
                        ),
                    }
                    return projected

                best_prev_kps = best_entry["kps"]
                smoothed = (
                    alpha_blend * kps_f + (1.0 - alpha_blend) * best_prev_kps
                ).astype(kps_f.dtype, copy=False)
                self._vr_kps_ema[best_key] = {
                    "theta": theta_f,
                    "phi": phi_f,
                    "mode": "pixel",
                    "kps": smoothed.copy(),
                    "frame": frame_number,
                    "identity_key": eff_identity,
                    "history": _record_history(history, frame_number, smoothed),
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
                "identity_key": identity_key,
            }
            if use_spherical and cur_rays is not None:
                init_entry["rays"] = cur_rays.copy()
                init_entry["history"] = (
                    [(int(frame_number), cur_rays.copy())]
                    if frame_number is not None
                    else []
                )
            else:
                init_entry["kps"] = kps_f.copy()
                init_entry["history"] = (
                    [(int(frame_number), kps_f.copy())]
                    if frame_number is not None
                    else []
                )
            self._vr_kps_ema[(eye_key, track_id)] = init_entry
            return kps_f.copy()

    @staticmethod
    def _rotate_frame_manual(
        frame_rgb: Optional[numpy.ndarray],
        frame_tensor: Optional[torch.Tensor],
        angle: int,
    ) -> Tuple[Optional[numpy.ndarray], Optional[torch.Tensor]]:
        """Rotate frame_rgb or frame_tensor matching torchvision v2.functional.rotate(expand=True)."""
        angle_mod = int(angle) % 360
        if angle_mod == 0:
            return frame_rgb, frame_tensor
        if frame_tensor is not None:
            if angle_mod in (90, 180, 270):
                rot_tensor = torch.rot90(
                    frame_tensor, k=angle_mod // 90, dims=(1, 2)
                ).contiguous()
            else:
                rot_tensor = v2.functional.rotate(
                    frame_tensor,
                    angle=angle_mod,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    expand=True,
                )
            return None, rot_tensor
        if frame_rgb is not None:
            cv_codes = {
                90: cv2.ROTATE_90_COUNTERCLOCKWISE,
                180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_CLOCKWISE,
            }
            if angle_mod in cv_codes:
                return cv2.rotate(frame_rgb, cv_codes[angle_mod]), None
            # Arbitrary non-90-multiple fallback via torchvision for exact parity
            t_tmp = torch.from_numpy(frame_rgb).permute(2, 0, 1)
            t_rot = v2.functional.rotate(
                t_tmp,
                angle=angle_mod,
                interpolation=v2.InterpolationMode.BILINEAR,
                expand=True,
            )
            return t_rot.permute(1, 2, 0).contiguous().numpy(), None
        return frame_rgb, frame_tensor

    @staticmethod
    def _deep_copy_kps_array(arr: numpy.ndarray) -> numpy.ndarray:
        """Deep-copy an ndarray including element buffers when ``dtype == object``."""
        if arr.dtype == object:
            out = numpy.empty(arr.shape, dtype=object)
            for idx in range(len(arr)):
                el = arr[idx]
                out[idx] = el.copy() if isinstance(el, numpy.ndarray) else el
            return out
        return arr.copy()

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
        *,
        stateless: bool = False,
        skip_manual_rotation: bool = False,
    ) -> Tuple[
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
        Optional[numpy.ndarray],
    ]:
        """Legacy 4-tuple wrapper around ``run_bundle`` returning ``(bboxes, kpss_5, kpss, kpss_203)``."""
        bundle = self.run_bundle(
            frame_rgb=frame_rgb,
            local_control_for_worker=local_control_for_worker,
            local_params_for_worker=local_params_for_worker,
            is_master_edit_active=is_master_edit_active,
            frame_tensor=frame_tensor,
            detector_control_override=detector_control_override,
            frame_number=frame_number,
            target_faces_override=target_faces_override,
            stateless=stateless,
            skip_manual_rotation=skip_manual_rotation,
        )
        if bundle is None:
            return None, None, None, None
        return bundle.as_legacy_tuple()

    @staticmethod
    def _detection_size(width: int, height: int, side: int) -> Tuple[int, int]:
        scale = side / float(max(height, width))
        return max(1, int(round(width * scale))), max(1, int(round(height * scale)))

    def _upload_picture(self, picture_rgb: numpy.ndarray) -> torch.Tensor:
        return (
            torch.from_numpy(numpy.ascontiguousarray(picture_rgb))
            .to(self.main_window.models_processor.device, non_blocking=True)
            .permute(2, 0, 1)
            .contiguous()
        )

    @step_times.part("search", TRACKING)
    def search_ahead(
        self, frame_bgr: numpy.ndarray, control: dict
    ) -> Optional[DetectionsAhead]:
        """The part of the detection that only depends on the picture: raw detections
        and the embedding of each face. Reads and writes no tracking state, so several
        threads can call it. None when ``run_bundle`` would not use the result."""
        detect_mode = str(control.get("DetectorModelSelection", "RetinaFace"))
        input_size = resolve_detector_input_size(control, detect_mode)
        side = self._detection_side(control, detect_mode, input_size)
        height, width = frame_bgr.shape[:2]
        if frame_bgr.ndim != 3 or max(height, width) <= side:
            return None
        size = self._detection_size(width, height, side)
        reduced = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
        picture = self._upload_picture(cv2.cvtColor(reduced, cv2.COLOR_BGR2RGB))
        worker = self.main_window.function_worker
        raw = worker.run_detect(
            picture,
            detect_mode,
            max_num=int(control.get("MaxFacesToDetectSlider", 20)),
            score=control.get("DetectorScoreSlider", 50) / 100.0,
            input_size=input_size,
            use_landmark_detection=False,
            from_points=control.get("DetectFromPointsToggle", False),
            rotation_angles=[0, 90, 180, 270]
            if control.get("AutoRotationToggle", False)
            else [0],
            use_mean_eyes=control.get("LandmarkMeanEyesToggle", False),
            control_override=control,
            raw_only=True,
        )
        found = DetectionsAhead(settings_key(control), picture, raw)
        model = str(control.get("RecognitionModelSelection", "Inswapper128ArcFace"))
        scale_x, scale_y = size[0] / float(width), size[1] / float(height)
        for box, points in zip(raw[0], raw[1]):
            # The same numbers as in _bundle_steps: they are the key of the result.
            box = numpy.array(box, dtype=numpy.float32)
            points = numpy.array(points, dtype=numpy.float32)
            box[[0, 2]] /= scale_x
            box[[1, 3]] /= scale_y
            points[:, 0] /= scale_x
            points[:, 1] /= scale_y
            if not (numpy.isfinite(box).all() and numpy.isfinite(points).all()):
                continue
            x1, y1, x2, y2 = faceutil.compute_face_box_roi(
                height, width, bbox=box, kps=points, scale=2.5, min_side=128
            )
            face = self._upload_picture(
                cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            )
            try:
                embedding, _ = worker.run_recognize_direct(
                    face, points - numpy.float32([x1, y1]), "Auto", model
                )
            except faceutil.FaceAlignmentError:
                continue  # run_bundle meets the same error and reports it
            if isinstance(embedding, numpy.ndarray) and embedding.size:
                found.embeddings[points.tobytes()] = embedding
        return found

    @staticmethod
    def _detection_side(control: dict, detect_mode: str, input_size: Any) -> int:
        needs_640 = (
            control.get("LandmarkDetectToggle", True)
            and control.get("LandmarkDetectModelSelection", "203") == "hrffa"
        )
        if (
            needs_640
            or detect_mode not in ("RetinaFace", "SCRFD")
            or input_size[0] >= 640
        ):
            return 640
        return 512

    @step_times.part("track", TRACKING)
    @torch.no_grad()
    def run_bundle(
        self,
        frame_rgb: Optional[numpy.ndarray],
        local_control_for_worker: dict,
        local_params_for_worker: Optional[dict] = None,
        is_master_edit_active: bool = False,
        frame_tensor: Optional[torch.Tensor] = None,
        detector_control_override: Optional[dict] = None,
        frame_number: int = -1,
        target_faces_override: Optional[dict] = None,
        *,
        stateless: bool = False,
        skip_manual_rotation: bool = False,
        ahead: Optional[DetectionsAhead] = None,
    ) -> Optional[FrameDetections]:
        """
        Executes face detection, target filtering, dense landmark extraction, and
        (when ``stateless=False``) ByteTrack tracking and Temporal EMA smoothing.

        When ``stateless=True``, runs the exact same detection, Step 3 landmark
        ordering, per-face 203 extraction, ``head_bboxes`` capture, and sanitization
        without reading or mutating any temporal tracker/EMA state on ``self``.
        """
        if stateless:
            return self._finish_steps(
                self._bundle_steps(
                    frame_rgb=frame_rgb,
                    local_control_for_worker=local_control_for_worker,
                    local_params_for_worker=local_params_for_worker,
                    is_master_edit_active=is_master_edit_active,
                    frame_tensor=frame_tensor,
                    detector_control_override=detector_control_override,
                    frame_number=frame_number,
                    target_faces_override=target_faces_override,
                    stateless=True,
                    skip_manual_rotation=skip_manual_rotation,
                )
            )
        with self._tracking_turn():
            return self._finish_steps(
                self._bundle_steps(
                    frame_rgb=frame_rgb,
                    local_control_for_worker=local_control_for_worker,
                    local_params_for_worker=local_params_for_worker,
                    is_master_edit_active=is_master_edit_active,
                    frame_tensor=frame_tensor,
                    detector_control_override=detector_control_override,
                    frame_number=frame_number,
                    target_faces_override=target_faces_override,
                    stateless=False,
                    skip_manual_rotation=skip_manual_rotation,
                    ahead=ahead,
                )
            )

    @contextlib.contextmanager
    def _tracking_turn(self) -> Iterator[None]:
        """Holds the tracking state, and applies a reset asked for meanwhile."""
        try:
            with self._run_lock:
                if self._pending_reset.is_set():
                    self._pending_reset.clear()
                    self._apply_reset_locked()
                try:
                    yield
                finally:
                    if self._pending_reset.is_set():
                        self._pending_reset.clear()
                        self._apply_reset_locked()
        finally:
            # Close lock-handoff window: if reset_state() set _pending_reset after
            # the inner finally check and failed non-blocking acquire before we
            # released _run_lock, apply it immediately now that _run_lock is free.
            if self._pending_reset.is_set() and self._run_lock.acquire(blocking=False):
                try:
                    if self._pending_reset.is_set():
                        self._pending_reset.clear()
                        self._apply_reset_locked()
                finally:
                    self._run_lock.release()

    @staticmethod
    def _finish_steps(steps: BundleSteps) -> Optional[FrameDetections]:
        while True:
            try:
                next(steps)
            except StopIteration as end:
                return end.value

    # The three steps of run_bundle, for several frames at the same time. The first and
    # the last use the tracking state: call them frame after frame. The landmarks, in
    # between, can be found on another thread.
    @step_times.part("track", TRACKING)
    @torch.no_grad()
    def track_step(self, **arguments: Any) -> BundleSteps:
        steps = self._bundle_steps(**arguments)
        with self._tracking_turn():
            next(steps, None)
        return steps

    @staticmethod
    @step_times.part("landmarks", TRACKING)
    @torch.no_grad()
    def landmark_step(steps: BundleSteps) -> None:
        next(steps, None)

    @step_times.part("smoothing", TRACKING)
    @torch.no_grad()
    def smoothing_step(
        self, steps: BundleSteps, tracked_at: Optional[int] = None
    ) -> Optional[FrameDetections]:
        """``tracked_at``: ``resets`` when the frame was tracked. After a reset, what
        an older frame gives must not be the start of the next ones."""
        with self._tracking_turn():
            found = self._finish_steps(steps)
            if tracked_at is not None and tracked_at != self._resets:
                for name in self.SMOOTHING_STATE:
                    getattr(self, name).clear()
            return found

    @property
    def resets(self) -> int:
        return self._resets

    def _bundle_steps(
        self,
        frame_rgb: Optional[numpy.ndarray],
        local_control_for_worker: dict,
        local_params_for_worker: Optional[dict] = None,
        is_master_edit_active: bool = False,
        frame_tensor: Optional[torch.Tensor] = None,
        detector_control_override: Optional[dict] = None,
        frame_number: int = -1,
        target_faces_override: Optional[dict] = None,
        *,
        stateless: bool = False,
        skip_manual_rotation: bool = False,
        ahead: Optional[DetectionsAhead] = None,
    ) -> BundleSteps:
        """``run_bundle``, stopping before the landmarks and before the smoothing."""
        control = detector_control_override or local_control_for_worker
        frame_face_embeddings: Optional[Tuple[str, List[Optional[numpy.ndarray]]]] = (
            None
        )
        frame_head_bboxes: Optional[numpy.ndarray] = None
        if not stateless:
            self._last_frame_face_embeddings = None
            self._last_frame_face_metadata = []
            self._last_frame_head_bboxes = None

        # VR180 requires specialized spherical detection performed within the FrameWorker.
        if control.get("VR180ModeEnableToggle", False):
            return None

        # ManualRotation is applied here in the exact same coordinate space as
        # StandardProcessor so ByteTrack, temporal rescue, and EMA smoothing remain active.
        manual_rot_enabled = bool(control.get("ManualRotationEnableToggle", False))
        manual_rot_angle = (
            int(control.get("ManualRotationAngleSlider", 0)) % 360
            if manual_rot_enabled
            else 0
        )
        if not stateless:
            rot_key = (manual_rot_enabled, manual_rot_angle)
            if (
                self._last_rotation_key is not None
                and self._last_rotation_key != rot_key
            ):
                self.reset_state()
            self._last_rotation_key = rot_key

        if not skip_manual_rotation and manual_rot_enabled and manual_rot_angle != 0:
            frame_rgb, frame_tensor = self._rotate_frame_manual(
                frame_rgb, frame_tensor, manual_rot_angle
            )

        # NOTE: No explicit CUDA stream context is used here.
        # Wrapping detection in torch.cuda.stream(current_stream) caused stream corruption:
        # the feeder thread and FrameWorker pool both share the default CUDA stream, so
        # synchronize() in the feeder stalled ALL pending worker GPU ops, causing cascading
        # CUDA illegal-instruction crashes on TensorRT hardware (PR #176 regression).
        # ONNX Runtime manages its own internal streams; no wrapper is needed.
        use_landmark = control.get("LandmarkDetectToggle", True)
        landmark_mode = control.get("LandmarkDetectModelSelection", "203")
        from_points = control.get("DetectFromPointsToggle", False)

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

        _dp_obj = getattr(self.main_window, "default_parameters", None)
        _dp_data = getattr(_dp_obj, "data", None)
        default_params: Dict[str, Any]
        if isinstance(_dp_obj, ParametersDict):
            _dp_fallback = getattr(_dp_obj, "_default_parameters", None)
            default_params = (
                {**_dp_fallback, **_dp_obj.data}
                if isinstance(_dp_fallback, Mapping)
                else dict(_dp_obj.data)
            )
        elif isinstance(_dp_data, Mapping):
            default_params = dict(_dp_data)
        elif isinstance(_dp_obj, Mapping):
            default_params = dict(_dp_obj)
        else:
            default_params = {}

        # Check if any target face (explicitly configured or falling back to default_params)
        # requires pre-swap 203-point landmarks. Evaluated per matched face in Step 3.
        requires_203 = False
        if local_params_for_worker:
            for face_id, face_params in local_params_for_worker.items():
                if isinstance(face_params, Mapping) and self._face_params_require_203(
                    face_params, is_master_edit_active
                ):
                    requires_203 = True
                    break
        if not requires_203 and default_params:
            has_default_fallback_target = (not local_params_for_worker) or any(
                (
                    tid not in local_params_for_worker
                    and str(tid) not in local_params_for_worker
                )
                for tid in target_faces.keys()
            )
            if has_default_fallback_target and self._face_params_require_203(
                default_params, is_master_edit_active
            ):
                requires_203 = True

        show_bboxes = control.get(
            "ShowAllDetectedFacesBBoxToggle", False
        ) or control.get("ShowByteTrackBBoxToggle", False)

        if len(target_faces) == 0 and not show_bboxes:
            yield
            yield
            if owns_frame_tensor and frame_tensor is not None:
                del frame_tensor

            if not stateless:
                # Clear smoothing states since target is lost/non-existent
                self._smoothed_kps.clear()
                self._smoothed_dense_kps.clear()
                self._smoothed_dense_kps_203.clear()
                self._dense_kps_203_misses.clear()
                self._smoothed_track_missed.clear()

            return FrameDetections(
                bboxes=numpy.empty((0, 4), dtype=numpy.float32),
                kpss_5=numpy.empty((0, 5, 2), dtype=numpy.float32),
                kpss=numpy.empty((0, 68, 2), dtype=numpy.float32),
                kpss_203=numpy.empty((0, 203, 2), dtype=numpy.float32),
            )

        detect_mode = control.get("DetectorModelSelection", "RetinaFace")
        if not stateless:
            smoothing_config = (
                str(detect_mode),
                bool(use_landmark),
                str(landmark_mode),
                bool(control.get("LandmarkMeanEyesToggle", False)),
                bool(from_points),
            )
            if (
                self._last_smoothing_config is not None
                and self._last_smoothing_config != smoothing_config
            ):
                self._smoothed_kps.clear()
                self._smoothed_dense_kps.clear()
                self._smoothed_dense_kps_203.clear()
                self._dense_kps_203_misses.clear()
                self._smoothed_track_missed.clear()
            self._last_smoothing_config = smoothing_config
        detector_input_size = resolve_detector_input_size(control, str(detect_mode))
        target_det_side = self._detection_side(
            control, str(detect_mode), detector_input_size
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
        if not use_cpu_roi_detection or (
            ahead is not None and ahead.settings != settings_key(control)
        ):
            ahead = None  # the settings changed since: search again

        if use_cpu_roi_detection:
            assert frame_rgb is not None
            orig_h, orig_w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
            det_w, det_h = self._detection_size(orig_w, orig_h, target_det_side)
            det_scale_x = det_w / float(orig_w)
            det_scale_y = det_h / float(orig_h)
            det_tensor = (
                ahead.picture
                if ahead is not None
                else self._upload_picture(
                    cv2.resize(
                        frame_rgb, (det_w, det_h), interpolation=cv2.INTER_AREA
                    )
                )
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
        det_call_kwargs: Dict[str, Any] = {
            "max_num": int(control.get("MaxFacesToDetectSlider", 20)),
            "score": control.get("DetectorScoreSlider", 50) / 100.0,
            "input_size": detector_input_size,
            "use_landmark_detection": False,
            "from_points": from_points,
            "rotation_angles": [0]
            if not control.get("AutoRotationToggle", False)
            else [0, 90, 180, 270],
            "use_mean_eyes": control.get("LandmarkMeanEyesToggle", False),
            "control_override": control,
            "bypass_bytetrack": bool(stateless),
            "return_scores": True,
            "return_track_ids": not stateless,
        }
        if ahead is not None:
            det_call_kwargs["raw_detections"] = ahead.raw_detections
        if self._own_tracking is not None:
            det_call_kwargs["tracking"] = self._own_tracking
        try:
            det_res = self.main_window.function_worker.run_detect(
                detect_input_tensor, detect_mode, **det_call_kwargs
            )
        except TypeError:
            det_call_kwargs.pop("return_track_ids", None)
            det_res = self.main_window.function_worker.run_detect(
                detect_input_tensor, detect_mode, **det_call_kwargs
            )

        raw_bt_track_ids: Optional[List[Optional[int]]] = None
        if len(det_res) == 5:
            bboxes, kpss_5, _, det_scores, raw_bt_track_ids = det_res
        elif len(det_res) == 4:
            bboxes, kpss_5, _, det_scores = det_res
        else:
            bboxes, kpss_5, _ = det_res
            det_scores = None

        if not stateless and raw_bt_track_ids is None:
            get_bt_ids = getattr(
                self.main_window.function_worker, "get_last_track_ids", None
            )
            if callable(get_bt_ids):
                raw_bt_track_ids = list(get_bt_ids() or [])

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
                if (
                    det_scores is not None
                    and hasattr(det_scores, "__len__")
                    and len(det_scores) == len(finite_mask)
                ):
                    det_scores = numpy.asarray(det_scores)[finite_mask]
                if raw_bt_track_ids is not None and len(raw_bt_track_ids) == len(
                    finite_mask
                ):
                    raw_bt_track_ids = [
                        tid
                        for tid, keep in zip(raw_bt_track_ids, finite_mask)
                        if bool(keep)
                    ]

        all_detected_bboxes = (
            bboxes.copy()
            if isinstance(bboxes, numpy.ndarray) and bboxes.shape[0] > 0
            else numpy.empty((0, 4), dtype=numpy.float32)
        )
        all_detected_kpss_5 = (
            kpss_5.copy()
            if isinstance(kpss_5, numpy.ndarray) and kpss_5.shape[0] > 0
            else numpy.empty((0, 5, 2), dtype=numpy.float32)
        )
        face_track_ids: List[int] = (
            list(range(len(bboxes)))
            if stateless
            else (
                self._resolve_face_track_ids(bboxes, raw_bt_track_ids)
                if isinstance(bboxes, numpy.ndarray) and bboxes.shape[0] > 0
                else []
            )
        )

        # --- STEP 2: IDENTITY MATCHING, POST-LANDMARK RETRY & SAFE RESCUE ---
        valid_indices: list[int] = []
        valid_face_meta: list[Dict[str, Any]] = []
        temporal_memory_this_frame: list[Dict[str, Any]] = []
        pre_refined_landmarks: Dict[int, Dict[str, Any]] = {}
        refreshed_emb_indices: set[int] = set()
        head_bboxes: Optional[numpy.ndarray] = None

        # Safely copy the target faces dictionary to avoid concurrent access issues from the UI thread.
        if target_faces_override is not None:
            target_faces = dict(target_faces_override)
        else:
            try:
                target_faces = dict(self.main_window.target_faces)
            except Exception:
                target_faces = {}

        rec_model = str(control.get("RecognitionModelSelection", "Inswapper128ArcFace"))
        lm_score_thresh = float(control.get("LandmarkDetectScoreSlider", 50)) / 100.0
        min_lm_score_gate = max(0.20, lm_score_thresh * 0.5)

        def _extract_embedding_for_face(
            face_bbox: numpy.ndarray, face_kps5: numpy.ndarray
        ) -> Optional[numpy.ndarray]:
            if ahead is not None:
                key = numpy.asarray(face_kps5, dtype=numpy.float32).tobytes()
                if key in ahead.embeddings:
                    return ahead.embeddings[key]
            recognition_image, recognition_kps = frame_tensor, face_kps5
            if use_cpu_roi_detection and frame_rgb is not None:
                rx1, ry1, rx2, ry2 = faceutil.compute_face_box_roi(
                    int(frame_rgb.shape[0]),
                    int(frame_rgb.shape[1]),
                    bbox=face_bbox,
                    kps=face_kps5,
                    scale=2.5,
                    min_side=128,
                )
                recognition_image = _upload_face_roi(rx1, ry1, rx2, ry2)
                recognition_kps = face_kps5.astype(numpy.float32, copy=True)
                recognition_kps[:, 0] -= rx1
                recognition_kps[:, 1] -= ry1
            try:
                emb, _ = self.main_window.function_worker.run_recognize_direct(
                    recognition_image, recognition_kps, "Auto", rec_model
                )
            except faceutil.FaceAlignmentError as error:
                print(
                    f"[WARN] Frame {frame_number}: "
                    f"skipping face during detection: {error}"
                )
                return None
            finally:
                del recognition_image
            if emb is None or not isinstance(emb, numpy.ndarray) or emb.size == 0:
                return None
            return emb

        def _ensure_frame_head_bboxes() -> Optional[numpy.ndarray]:
            nonlocal head_bboxes
            if head_bboxes is not None:
                return head_bboxes
            if not (use_landmark and landmark_mode == "hrffa"):
                return None
            run_head_det = getattr(
                self.main_window.function_worker, "run_detect_head_bboxes", None
            )
            if not callable(run_head_det):
                return None
            detected_heads = run_head_det(detect_input_tensor)
            if (
                (use_cpu_roi_detection or use_gpu_downscale_detection)
                and detected_heads is not None
                and len(detected_heads) > 0
            ):
                detected_heads = numpy.asarray(
                    detected_heads, dtype=numpy.float32
                ).copy()
                detected_heads[:, [0, 2]] /= det_scale_x
                detected_heads[:, [1, 3]] /= det_scale_y
            head_bboxes = detected_heads
            return head_bboxes

        def _refine_single_face_landmarks(
            orig_face_idx: int,
            face_bbox: numpy.ndarray,
            face_kps5: numpy.ndarray,
            assigned_head_box: Optional[numpy.ndarray],
            det_score_i: Optional[float],
            preuploaded_roi: Optional[Tuple[int, int, torch.Tensor]] = None,
        ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], bool]:
            """Run standard landmark model on one face with neighbor suppression & spatial guard.

            Returns ``(dense_kps, accepted_kps5_or_None, was_rejected_for_drift)``.
            """
            from app.processors.face_detectors import FaceDetectors

            neighbor_boxes_full = [
                all_detected_bboxes[j]
                for j in range(len(all_detected_bboxes))
                if j != orig_face_idx
            ]

            owns_lm_roi = False
            if preuploaded_roi is not None:
                lm_x1, lm_y1, lm_img = preuploaded_roi
                extra_heads = (
                    numpy.asarray([assigned_head_box], dtype=numpy.float32)
                    if assigned_head_box is not None
                    else None
                )
                lm_bbox = face_bbox.astype(numpy.float32, copy=True)
                lm_bbox[[0, 2]] -= lm_x1
                lm_bbox[[1, 3]] -= lm_y1
                lm_kps5 = face_kps5.astype(numpy.float32, copy=True)
                lm_kps5[:, 0] -= lm_x1
                lm_kps5[:, 1] -= lm_y1
                lm_heads = None
                if extra_heads is not None:
                    lm_heads = extra_heads.copy()
                    lm_heads[:, [0, 2]] -= lm_x1
                    lm_heads[:, [1, 3]] -= lm_y1
                elif landmark_mode == "hrffa" and head_bboxes is not None:
                    lm_heads = numpy.empty((0, 5), dtype=numpy.float32)
                lm_neighbors = []
                for nb in neighbor_boxes_full:
                    shifted_nb = nb.astype(numpy.float32, copy=True)
                    shifted_nb[[0, 2]] -= lm_x1
                    shifted_nb[[1, 3]] -= lm_y1
                    lm_neighbors.append(shifted_nb)
            elif use_cpu_roi_detection and frame_rgb is not None:
                extra_heads = (
                    numpy.asarray([assigned_head_box], dtype=numpy.float32)
                    if assigned_head_box is not None
                    else None
                )
                lm_x1, lm_y1, lm_x2, lm_y2 = faceutil.compute_face_box_roi(
                    int(frame_rgb.shape[0]),
                    int(frame_rgb.shape[1]),
                    bbox=face_bbox,
                    kps=face_kps5,
                    scale=3.0,
                    min_side=128,
                    extra_boxes=extra_heads,
                )
                lm_img = _upload_face_roi(lm_x1, lm_y1, lm_x2, lm_y2)
                owns_lm_roi = True
                lm_bbox = face_bbox.astype(numpy.float32, copy=True)
                lm_bbox[[0, 2]] -= lm_x1
                lm_bbox[[1, 3]] -= lm_y1
                lm_kps5 = face_kps5.astype(numpy.float32, copy=True)
                lm_kps5[:, 0] -= lm_x1
                lm_kps5[:, 1] -= lm_y1
                lm_heads = None
                if extra_heads is not None:
                    lm_heads = extra_heads.copy()
                    lm_heads[:, [0, 2]] -= lm_x1
                    lm_heads[:, [1, 3]] -= lm_y1
                elif landmark_mode == "hrffa" and head_bboxes is not None:
                    lm_heads = numpy.empty((0, 5), dtype=numpy.float32)
                lm_neighbors = []
                for nb in neighbor_boxes_full:
                    shifted_nb = nb.astype(numpy.float32, copy=True)
                    shifted_nb[[0, 2]] -= lm_x1
                    shifted_nb[[1, 3]] -= lm_y1
                    lm_neighbors.append(shifted_nb)
            else:
                lm_x1, lm_y1 = 0, 0
                lm_img = frame_tensor
                lm_bbox = face_bbox
                lm_kps5 = face_kps5
                lm_heads = (
                    numpy.asarray([assigned_head_box], dtype=numpy.float32)
                    if assigned_head_box is not None
                    else (
                        numpy.empty((0, 5), dtype=numpy.float32)
                        if (landmark_mode == "hrffa" and head_bboxes is not None)
                        else head_bboxes
                    )
                )
                lm_neighbors = neighbor_boxes_full

            lm_kwargs: Dict[str, Any] = {
                "detect_mode": landmark_mode,
                "score": lm_score_thresh,
                "use_mean_eyes": control.get("LandmarkMeanEyesToggle", False),
                "from_points": from_points,
                "head_bboxes": lm_heads,
            }
            if lm_neighbors:
                lm_kwargs["neighbor_bboxes"] = lm_neighbors

            lm_std_5, lm_kpss, lm_scores = (
                self.main_window.function_worker.run_detect_landmark(
                    lm_img, lm_bbox, lm_kps5, **lm_kwargs
                )
            )
            if owns_lm_roi:
                del lm_img

            dense_out = face_kps5.copy()
            accepted_kps5: Optional[numpy.ndarray] = None
            rejected_for_drift = False

            if len(lm_kpss) > 0:
                dense_out = numpy.asarray(lm_kpss, dtype=numpy.float32).copy()
                if lm_x1 or lm_y1:
                    dense_out[:, 0] += lm_x1
                    dense_out[:, 1] += lm_y1

                if len(lm_std_5) > 0:
                    lm_std_5_shifted = numpy.asarray(
                        lm_std_5, dtype=numpy.float32
                    ).copy()
                    if lm_x1 or lm_y1:
                        lm_std_5_shifted[:, 0] += lm_x1
                        lm_std_5_shifted[:, 1] += lm_y1

                    if FaceDetectors.should_replace_kps5(
                        landmark_mode,
                        lm_scores,
                        det_score_i,
                        refined_kps5=lm_std_5_shifted,
                        face_bbox=face_bbox,
                        original_kps5=face_kps5,
                        all_face_bboxes=all_detected_bboxes,
                        face_index=orig_face_idx,
                        min_landmark_score=min_lm_score_gate,
                    ):
                        accepted_kps5 = lm_std_5_shifted
                    else:
                        rejected_for_drift = True

            return dense_out, accepted_kps5, rejected_for_drift

        def _match_faces_for_frame(
            emb_list: List[Optional[numpy.ndarray]],
            tids: List[int],
        ) -> List[Tuple[Any | None, Any | None, float]]:
            use_hungarian = (
                find_best_target_match is _DEFAULT_FIND_BEST_TARGET_MATCH
                and self._targets_have_embeddings(target_faces, rec_model)
            )
            if use_hungarian:
                preferred_ids = (
                    [None] * len(tids)
                    if stateless
                    else [
                        self._track_identity_memory.get(tid, {}).get("locked_target_id")
                        for tid in tids
                    ]
                )
                return assign_faces_to_targets(
                    emb_list,
                    self.main_window.function_worker,
                    target_faces,
                    local_params_for_worker or {},
                    default_params,
                    rec_model,
                    only_best_match=bool(
                        control.get("SwapOnlyBestMatchEnableToggle", False)
                    ),
                    preferred_target_ids=preferred_ids,
                )

            results: List[Tuple[Any | None, Any | None, float]] = []
            for emb in emb_list:
                if emb is None:
                    results.append((None, None, -1.0))
                else:
                    results.append(
                        find_best_target_match(
                            emb,
                            self.main_window.function_worker,
                            target_faces,
                            local_params_for_worker or {},
                            default_params,
                            rec_model,
                        )
                    )
            return results

        if (
            isinstance(bboxes, numpy.ndarray)
            and bboxes.shape[0] > 0
            and len(target_faces) > 0
        ):
            num_detected = len(kpss_5)
            all_embeddings_by_idx: Dict[int, numpy.ndarray] = {}

            for i in range(num_detected):
                face_emb = _extract_embedding_for_face(bboxes[i], kpss_5[i])
                if face_emb is not None:
                    all_embeddings_by_idx[i] = face_emb

            # 1. Optimal Hungarian 1-to-1 Matching (or monkeypatched matcher in unit tests)
            emb_list_initial: List[Optional[numpy.ndarray]] = [
                all_embeddings_by_idx.get(i) for i in range(num_detected)
            ]
            match_results = _match_faces_for_frame(emb_list_initial, face_track_ids)

            # 1.5 Post-Landmark ArcFace Retry for eligible unmatched faces (extreme poses)
            unmatched_for_retry = [
                i
                for i in range(num_detected)
                if match_results[i][0] is None
                and i in all_embeddings_by_idx
                and is_detected_face_eligible_for_matching(kpss_5[i], bboxes[i], 20)
            ]
            if use_landmark and unmatched_for_retry:
                from app.processors.face_landmark_detectors import (
                    assign_head_bboxes_to_faces,
                )

                frame_heads = _ensure_frame_head_bboxes()
                retry_assigned_heads = (
                    assign_head_bboxes_to_faces(frame_heads, bboxes)
                    if (frame_heads is not None and len(frame_heads) > 0)
                    else [None] * num_detected
                )
                any_retry_updated = False
                for i in unmatched_for_retry:
                    det_score_i = (
                        float(det_scores[i])
                        if (det_scores is not None and i < len(det_scores))
                        else None
                    )
                    orig_kps5_retry = kpss_5[i].copy()
                    dense_kps, accepted_kps5, was_rejected = (
                        _refine_single_face_landmarks(
                            i,
                            bboxes[i],
                            kpss_5[i],
                            retry_assigned_heads[i],
                            det_score_i,
                        )
                    )
                    pre_refined_landmarks[i] = {
                        "dense_kps": dense_kps,
                        "accepted_kps5": accepted_kps5,
                        "rejected": was_rejected,
                    }
                    if accepted_kps5 is not None:
                        kpss_5[i] = accepted_kps5
                        retry_shift = float(
                            numpy.mean(
                                numpy.linalg.norm(
                                    accepted_kps5 - orig_kps5_retry, axis=1
                                )
                            )
                        )
                        if retry_shift > 1.5:
                            retry_emb = _extract_embedding_for_face(
                                bboxes[i], kpss_5[i]
                            )
                            if retry_emb is not None:
                                all_embeddings_by_idx[i] = retry_emb
                                refreshed_emb_indices.add(i)
                                any_retry_updated = True

                if any_retry_updated:
                    emb_list_retry = [
                        all_embeddings_by_idx.get(i) for i in range(num_detected)
                    ]
                    match_results = _match_faces_for_frame(
                        emb_list_retry, face_track_ids
                    )

            # Collect verified faces & apply track-level identity lock hysteresis
            verified_indices_set: set[int] = set()
            claimed_target_ids: set[str] = set()
            for i in range(num_detected):
                tgt, _params, score_val = match_results[i]
                if tgt is not None:
                    tid_str = self._target_id_str(tgt)
                    if tid_str is not None:
                        claimed_target_ids.add(tid_str)

            unverified_current_indices: list[int] = []
            unverified_embeddings: Dict[int, numpy.ndarray] = {}
            valid_target_id_keys = {str(k) for k in target_faces.keys()} | {
                str(getattr(v, "face_id", k))
                for k, v in target_faces.items()
                if not isinstance(v, Mapping)
            }

            for i in range(num_detected):
                face_emb = all_embeddings_by_idx.get(i)
                if face_emb is None:
                    continue
                tgt, _params, score_val = match_results[i]
                tid = face_track_ids[i]
                if tgt is not None:
                    matched_tid_str = self._target_id_str(tgt)
                    if not stateless:
                        mem = self._track_identity_memory.get(tid)
                        # Hysteresis: prevent single-frame identity flips on an established track
                        if (
                            mem is not None
                            and matched_tid_str is not None
                            and mem.get("locked_target_id") is not None
                            and mem["locked_target_id"] != matched_tid_str
                            and mem["locked_target_id"] in valid_target_id_keys
                            and mem["locked_target_id"] not in claimed_target_ids
                        ):
                            prev_locked_id = str(mem["locked_target_id"])
                            prev_score = float(mem.get("last_match_score", 0.0))
                            if (
                                score_val <= prev_score + 8.0
                                and int(mem.get("consecutive_strong_switch", 0)) < 1
                            ):
                                mem["consecutive_strong_switch"] = (
                                    int(mem.get("consecutive_strong_switch", 0)) + 1
                                )
                                matched_tid_str = prev_locked_id
                            else:
                                mem["consecutive_strong_switch"] = 0
                        elif mem is not None:
                            mem["consecutive_strong_switch"] = 0

                        self._track_identity_memory[tid] = {
                            "locked_target_id": matched_tid_str,
                            "last_bbox": bboxes[i].copy(),
                            "last_good_emb": face_emb.copy(),
                            "missed_frames": 0,
                            "consecutive_rescued": 0,
                            "consecutive_strong_switch": int(
                                mem.get("consecutive_strong_switch", 0)
                                if mem is not None
                                else 0
                            ),
                            "last_match_score": float(score_val),
                        }
                    verified_indices_set.add(i)
                    valid_indices.append(i)
                    valid_face_meta.append(
                        {
                            "track_id": None if stateless else tid,
                            "locked_target_id": matched_tid_str,
                            "match_status": "matched",
                            "match_score": float(score_val),
                            "landmarks_rejected": bool(
                                pre_refined_landmarks.get(i, {}).get("rejected", False)
                            ),
                        }
                    )
                    if not stateless:
                        temporal_memory_this_frame.append(
                            {
                                "bbox": bboxes[i].copy(),
                                "emb": face_emb,
                                "track_id": tid,
                                "locked_target_id": matched_tid_str,
                            }
                        )
                else:
                    unverified_current_indices.append(i)
                    unverified_embeddings[i] = face_emb

            # 2. Safe Temporal Rescue Pass (excludes prev_bboxes already claimed by
            # verified faces and preserves the rescued track's specific locked_target_id)
            used_curr_indices: set[int] = set()
            if not stateless and len(unverified_current_indices) > 0:
                prev_mem = getattr(self, "_temporal_memory", []) or []
                used_prev_indices: set[int] = set()

                # Pre-exclude previous-frame entries already occupied by verified faces
                verified_tids = {face_track_ids[v_i] for v_i in verified_indices_set}
                for prev_idx, prev_entry in enumerate(prev_mem):
                    if prev_entry.get("track_id") in verified_tids:
                        used_prev_indices.add(prev_idx)
                        continue
                    prev_box = prev_entry.get("bbox")
                    if prev_box is None:
                        continue
                    for v_i in verified_indices_set:
                        if self._bbox_iou(bboxes[v_i], prev_box) > 0.30:
                            used_prev_indices.add(prev_idx)
                            break

                max_rescue_frames = 5
                # First try rescuing via active track_id identity memory
                for curr_idx in list(unverified_current_indices):
                    tid = face_track_ids[curr_idx]
                    mem = self._track_identity_memory.get(tid)
                    if mem is None:
                        continue
                    locked_tid = mem.get("locked_target_id")
                    if (
                        locked_tid is None
                        or locked_tid not in valid_target_id_keys
                        or locked_tid in claimed_target_ids
                        or int(mem.get("consecutive_rescued", 0)) >= max_rescue_frames
                    ):
                        continue
                    raw_curr_emb = unverified_embeddings.get(curr_idx)
                    raw_prev_emb = mem.get("last_good_emb")
                    if (
                        raw_curr_emb is None
                        or raw_prev_emb is None
                        or getattr(raw_curr_emb, "size", 0) == 0
                        or getattr(raw_prev_emb, "size", 0) == 0
                    ):
                        continue
                    curr_flat = raw_curr_emb.flatten()
                    prev_flat = raw_prev_emb.flatten()
                    frame_sim = float(
                        numpy.dot(curr_flat, prev_flat)
                        / (
                            numpy.linalg.norm(curr_flat) * numpy.linalg.norm(prev_flat)
                            + 1e-8
                        )
                    )
                    if frame_sim > 0.65:
                        mem["consecutive_rescued"] = (
                            int(mem.get("consecutive_rescued", 0)) + 1
                        )
                        mem["missed_frames"] = 0
                        mem["last_bbox"] = bboxes[curr_idx].copy()
                        valid_indices.append(curr_idx)
                        valid_face_meta.append(
                            {
                                "track_id": tid,
                                "locked_target_id": locked_tid,
                                "match_status": "rescued",
                                "match_score": float(frame_sim * 100.0),
                                "landmarks_rejected": bool(
                                    pre_refined_landmarks.get(curr_idx, {}).get(
                                        "rejected", False
                                    )
                                ),
                            }
                        )
                        temporal_memory_this_frame.append(
                            {
                                "bbox": bboxes[curr_idx].copy(),
                                "emb": raw_curr_emb,
                                "track_id": tid,
                                "locked_target_id": locked_tid,
                            }
                        )
                        used_curr_indices.add(curr_idx)
                        claimed_target_ids.add(str(locked_tid))

                # Second, try unclaimed prev_mem IoU rescue for tracks that changed ID
                remaining_unverified = [
                    idx
                    for idx in unverified_current_indices
                    if idx not in used_curr_indices
                ]
                if remaining_unverified and prev_mem:
                    curr_bboxes = bboxes[remaining_unverified]
                    prev_bboxes = numpy.array(
                        [p["bbox"] for p in prev_mem], dtype=numpy.float32
                    )
                    xA = numpy.maximum(curr_bboxes[:, 0:1], prev_bboxes[:, 0])
                    yA = numpy.maximum(curr_bboxes[:, 1:2], prev_bboxes[:, 1])
                    xB = numpy.minimum(curr_bboxes[:, 2:3], prev_bboxes[:, 2])
                    yB = numpy.minimum(curr_bboxes[:, 3:4], prev_bboxes[:, 3])

                    interArea = numpy.maximum(0.0, xB - xA) * numpy.maximum(
                        0.0, yB - yA
                    )
                    boxAArea = (curr_bboxes[:, 2] - curr_bboxes[:, 0]) * (
                        curr_bboxes[:, 3] - curr_bboxes[:, 1]
                    )
                    boxBArea = (prev_bboxes[:, 2] - prev_bboxes[:, 0]) * (
                        prev_bboxes[:, 3] - prev_bboxes[:, 1]
                    )
                    denominator = boxAArea[:, None] + boxBArea - interArea
                    iou_matrix = numpy.where(
                        denominator > 0, interArea / denominator, 0.0
                    )

                    rows, cols = numpy.where(iou_matrix > 0.35)
                    iou_matches = [
                        (float(iou_matrix[r, c]), remaining_unverified[r], int(c))
                        for r, c in zip(rows, cols)
                    ]
                    iou_matches.sort(key=lambda x: x[0], reverse=True)

                    for _iou, curr_idx, prev_idx in iou_matches:
                        if (
                            curr_idx in used_curr_indices
                            or prev_idx in used_prev_indices
                        ):
                            continue
                        prev_entry = prev_mem[prev_idx]
                        locked_tid = prev_entry.get("locked_target_id")
                        if (
                            locked_tid is None
                            or locked_tid not in valid_target_id_keys
                            or locked_tid in claimed_target_ids
                        ):
                            continue
                        raw_curr_emb = unverified_embeddings.get(curr_idx)
                        raw_prev_emb = prev_entry.get("emb")
                        if (
                            raw_curr_emb is None
                            or raw_prev_emb is None
                            or getattr(raw_curr_emb, "size", 0) == 0
                            or getattr(raw_prev_emb, "size", 0) == 0
                        ):
                            continue
                        curr_emb = raw_curr_emb.flatten()
                        prev_emb = raw_prev_emb.flatten()
                        sim = float(
                            numpy.dot(curr_emb, prev_emb)
                            / (
                                numpy.linalg.norm(curr_emb)
                                * numpy.linalg.norm(prev_emb)
                                + 1e-8
                            )
                        )
                        if sim > 0.72:
                            tid = face_track_ids[curr_idx]
                            prev_tid = prev_entry.get("track_id")
                            prev_mem_track = (
                                self._track_identity_memory.get(prev_tid)
                                if prev_tid is not None
                                else None
                            )
                            prev_rescued_count = (
                                int(prev_mem_track.get("consecutive_rescued", 0))
                                if prev_mem_track is not None
                                else 0
                            )
                            if prev_rescued_count >= max_rescue_frames:
                                continue
                            self._track_identity_memory[tid] = {
                                "locked_target_id": locked_tid,
                                "last_bbox": bboxes[curr_idx].copy(),
                                "last_good_emb": raw_prev_emb.copy(),
                                "missed_frames": 0,
                                "consecutive_rescued": prev_rescued_count + 1,
                                "consecutive_strong_switch": 0,
                                "last_match_score": float(sim * 100.0),
                            }
                            valid_indices.append(curr_idx)
                            valid_face_meta.append(
                                {
                                    "track_id": tid,
                                    "locked_target_id": locked_tid,
                                    "match_status": "rescued",
                                    "match_score": float(sim * 100.0),
                                    "landmarks_rejected": bool(
                                        pre_refined_landmarks.get(curr_idx, {}).get(
                                            "rejected", False
                                        )
                                    ),
                                }
                            )
                            temporal_memory_this_frame.append(
                                {
                                    "bbox": bboxes[curr_idx].copy(),
                                    "emb": raw_curr_emb,
                                    "track_id": tid,
                                    "locked_target_id": locked_tid,
                                }
                            )
                            used_curr_indices.add(curr_idx)
                            used_prev_indices.add(prev_idx)
                            claimed_target_ids.add(str(locked_tid))

            if not stateless:
                # Age & prune unseen tracks in _track_identity_memory (matched/rescued only)
                seen_tids_this_frame = {m["track_id"] for m in valid_face_meta}
                stale_tids: List[int] = []
                for tid_key, mem_data in self._track_identity_memory.items():
                    if tid_key not in seen_tids_this_frame:
                        mem_data["missed_frames"] = (
                            int(mem_data.get("missed_frames", 0)) + 1
                        )
                        if mem_data["missed_frames"] > 30:
                            stale_tids.append(tid_key)
                for tid_key in stale_tids:
                    del self._track_identity_memory[tid_key]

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

            # Preserve unmatched faces for bbox overlay consistently in BOTH playback and
            # stateless preview (added AFTER temporal memory/track pruning so unmatched
            # bystanders never pollute temporal rescue or trigger heavy Step 3 landmarks).
            if show_bboxes:
                included_idx_set = set(valid_indices)
                for u_idx in range(num_detected):
                    if u_idx in included_idx_set or u_idx in used_curr_indices:
                        continue
                    valid_indices.append(u_idx)
                    valid_face_meta.append(
                        {
                            "track_id": None if stateless else face_track_ids[u_idx],
                            "locked_target_id": None,
                            "match_status": "unmatched",
                            "match_score": -1.0,
                            "landmarks_rejected": bool(
                                pre_refined_landmarks.get(u_idx, {}).get(
                                    "rejected", False
                                )
                            ),
                        }
                    )

            face_embeddings_for_worker: List[Optional[numpy.ndarray]] = [
                all_embeddings_by_idx.get(idx) for idx in valid_indices
            ]
            frame_face_embeddings = (
                str(rec_model),
                face_embeddings_for_worker,
            )
            if not stateless:
                self._last_frame_face_embeddings = frame_face_embeddings

        elif isinstance(bboxes, numpy.ndarray) and bboxes.shape[0] > 0:
            # Early Exit for No-Op Heavy Landmark Detection
            force_swap = control.get("ForceSwapToggle", True)
            show_bboxes = bool(
                control.get("ShowAllDetectedFacesBBoxToggle", False)
                or control.get("ShowByteTrackBBoxToggle", False)
            )
            if not force_swap and not requires_203 and not show_bboxes:
                valid_indices = []
                valid_face_meta = []
                if not stateless:
                    self._temporal_memory = []
            else:
                valid_indices = list(range(len(bboxes)))
                valid_face_meta = [
                    {
                        "track_id": None if stateless else face_track_ids[i],
                        "locked_target_id": None,
                        "match_status": "unmatched",
                        "match_score": -1.0,
                        "landmarks_rejected": False,
                    }
                    for i in range(len(bboxes))
                ]
                if not stateless:
                    temporal_memory_this_frame = []
                    for i in range(len(bboxes)):
                        dummy_emb = numpy.zeros((512,), dtype=numpy.float32)
                        temporal_memory_this_frame.append(
                            {
                                "bbox": bboxes[i].copy(),
                                "emb": dummy_emb,
                                "track_id": face_track_ids[i],
                                "locked_target_id": None,
                            }
                        )
                    self._temporal_memory = temporal_memory_this_frame

        # Apply the filter to eliminate background extras and non-targets
        filtered_bboxes = (
            bboxes[valid_indices]
            if valid_indices
            else numpy.empty((0, 4), dtype=numpy.float32)
        )
        filtered_kpss_5 = (
            kpss_5[valid_indices].copy()
            if valid_indices
            else numpy.empty((0, 5, 2), dtype=numpy.float32)
        )
        filtered_det_scores = (
            numpy.asarray(det_scores)[valid_indices]
            if (
                valid_indices
                and det_scores is not None
                and hasattr(det_scores, "__len__")
                and len(det_scores) == len(bboxes)
            )
            else None
        )

        # --- EARLY EXIT OPTIMIZATION ---
        # If the tracking/filtering rejected everyone, skip all heavy computations immediately.
        if len(filtered_bboxes) == 0:
            yield
            yield
            if owns_frame_tensor and frame_tensor is not None:
                del frame_tensor
            if det_tensor is not None:
                del det_tensor

            if not stateless:
                # Age smoothing tracks via TTL rather than wiping on a 1-frame detection drop
                expired_keys: List[Any] = []
                for tk in list(self._smoothed_kps.keys()):
                    missed = self._smoothed_track_missed.get(tk, 0) + 1
                    if missed > self._KPS_TRACK_TTL:
                        expired_keys.append(tk)
                    else:
                        self._smoothed_track_missed[tk] = missed
                for tk in expired_keys:
                    self._smoothed_kps.pop(tk, None)
                    self._smoothed_dense_kps.pop(tk, None)
                    self._smoothed_dense_kps_203.pop(tk, None)
                    self._dense_kps_203_misses.pop(tk, None)
                    self._smoothed_track_missed.pop(tk, None)
                self._last_frame_face_metadata = []

            return FrameDetections(
                bboxes=numpy.empty((0, 4), dtype=numpy.float32),
                kpss_5=numpy.empty((0, 5, 2), dtype=numpy.float32),
                kpss=numpy.empty((0, 68, 2), dtype=numpy.float32),
                kpss_203=numpy.empty((0, 203, 2), dtype=numpy.float32),
            )

        yield
        # --- STEP 3: HEAVY LANDMARK DETECTION (On target faces ONLY) ---
        num_targets = len(filtered_bboxes)

        # DYNAMIC ALLOCATION: Using lists to handle ANY landmark model dimension (5, 68, 98, 203, 478...)
        # and to prevent shape mismatch crashes if dense detection fails for a single face.
        filtered_kpss = []
        filtered_kpss_203 = []

        # 'hrffa' predicts on a whole-head crop; assign head boxes 1-to-1 so two
        # embracing faces never bind to the same head box.
        assigned_heads_filtered: List[Optional[numpy.ndarray]] = [None] * num_targets
        if use_landmark and landmark_mode == "hrffa" and num_targets > 0:
            from app.processors.face_landmark_detectors import (
                assign_head_bboxes_to_faces,
            )

            frame_heads = _ensure_frame_head_bboxes()
            if frame_heads is not None and len(frame_heads) > 0:
                assigned_heads_filtered = assign_head_bboxes_to_faces(
                    frame_heads, filtered_bboxes
                )

        if det_tensor is not None:
            del det_tensor
            det_tensor = None

        any_face_extracted_203 = False
        filtered_face_requested_203: List[bool] = []

        for i in range(num_targets):
            orig_face_idx = valid_indices[i]
            current_bbox = filtered_bboxes[i]
            current_kps5 = filtered_kpss_5[i]
            coarse_kps5_before_refine = current_kps5.copy()

            # Critical fallback: default to 5 points if heavy detection fails
            kps_standard = current_kps5.copy()
            kps_203_local = numpy.zeros((203, 2), dtype=numpy.float32)

            meta_i = valid_face_meta[i] if i < len(valid_face_meta) else {}
            # Skip heavy dense/203 landmark extraction for unmatched bystanders kept
            # solely for ShowAllDetectedFacesBBoxToggle overlay when targets exist.
            if len(target_faces) > 0 and meta_i.get("match_status") == "unmatched":
                filtered_kpss_203.append(kps_203_local)
                filtered_face_requested_203.append(False)
                filtered_kpss.append(kps_standard)
                continue

            neighbor_boxes_full = [
                all_detected_bboxes[j]
                for j in range(len(all_detected_bboxes))
                if j != orig_face_idx
            ]

            locked_tid_i = meta_i.get("locked_target_id")
            if locked_tid_i is not None:
                fp_i = None
                if isinstance(local_params_for_worker, Mapping):
                    fp_i = local_params_for_worker.get(locked_tid_i)
                    if fp_i is None:
                        fp_i = local_params_for_worker.get(str(locked_tid_i))
                    if fp_i is None and isinstance(locked_tid_i, str):
                        try:
                            fp_i = local_params_for_worker.get(int(locked_tid_i))
                        except ValueError:
                            pass
                if isinstance(fp_i, Mapping):
                    effective_fp_i: Mapping[str, Any]
                    if isinstance(fp_i, ParametersDict):
                        if default_params:
                            fp_defaults = getattr(fp_i, "_default_parameters", None)
                            merged_defaults = (
                                {**default_params, **fp_defaults}
                                if isinstance(fp_defaults, Mapping)
                                else default_params
                            )
                            effective_fp_i = ParametersDict(fp_i.data, merged_defaults)
                        else:
                            effective_fp_i = fp_i
                    else:
                        effective_fp_i = (
                            {**default_params, **fp_i} if default_params else fp_i
                        )
                    face_requires_203 = self._face_params_require_203(
                        effective_fp_i, is_master_edit_active
                    )
                else:
                    face_requires_203 = (
                        self._face_params_require_203(
                            default_params, is_master_edit_active
                        )
                        if default_params
                        else False
                    )
            else:
                face_requires_203 = bool(requires_203)

            # Share a single CPU->GPU ROI upload across Step 3a + Step 3b when both run.
            shared_roi_bounds: Optional[Tuple[int, int, int, int]] = None
            shared_roi_gpu: Optional[torch.Tensor] = None
            if (
                use_cpu_roi_detection
                and frame_rgb is not None
                and use_landmark
                and orig_face_idx not in pre_refined_landmarks
                and face_requires_203
                and landmark_mode != "203"
            ):
                extra_heads_shared = (
                    numpy.asarray([assigned_heads_filtered[i]], dtype=numpy.float32)
                    if assigned_heads_filtered[i] is not None
                    else None
                )
                s_x1, s_y1, s_x2, s_y2 = faceutil.compute_face_box_roi(
                    int(frame_rgb.shape[0]),
                    int(frame_rgb.shape[1]),
                    bbox=current_bbox,
                    kps=current_kps5,
                    scale=3.0,
                    min_side=128,
                    extra_boxes=extra_heads_shared,
                )
                shared_roi_bounds = (s_x1, s_y1, s_x2, s_y2)
                shared_roi_gpu = _upload_face_roi(s_x1, s_y1, s_x2, s_y2)

            # STEP 3a: Extract standard dense landmarks FIRST so kps_5 refinement
            # (and Step 2 cached landmarks) seeds any subsequent 203 extraction cleanly.
            std_produced_valid_203 = False
            try:
                if use_landmark:
                    if orig_face_idx in pre_refined_landmarks:
                        cached_lm = pre_refined_landmarks[orig_face_idx]
                        kps_standard = cached_lm["dense_kps"].copy()
                        if cached_lm["accepted_kps5"] is not None:
                            filtered_kpss_5[i] = cached_lm["accepted_kps5"].copy()
                        if cached_lm["rejected"]:
                            valid_face_meta[i]["landmarks_rejected"] = True
                    else:
                        det_score_i = (
                            float(filtered_det_scores[i])
                            if (
                                filtered_det_scores is not None
                                and i < len(filtered_det_scores)
                            )
                            else None
                        )
                        pre_roi_arg = (
                            (
                                shared_roi_bounds[0],
                                shared_roi_bounds[1],
                                shared_roi_gpu,
                            )
                            if (
                                shared_roi_bounds is not None
                                and shared_roi_gpu is not None
                            )
                            else None
                        )
                        dense_kps, accepted_kps5, was_rejected = (
                            _refine_single_face_landmarks(
                                orig_face_idx,
                                current_bbox,
                                current_kps5,
                                assigned_heads_filtered[i],
                                det_score_i,
                                preuploaded_roi=pre_roi_arg,
                            )
                        )
                        kps_standard = dense_kps
                        if accepted_kps5 is not None:
                            filtered_kpss_5[i] = accepted_kps5
                        elif was_rejected:
                            valid_face_meta[i]["landmarks_rejected"] = True
                    std_produced_valid_203 = bool(
                        landmark_mode == "203"
                        and isinstance(kps_standard, numpy.ndarray)
                        and kps_standard.shape == (203, 2)
                        and not numpy.all(kps_standard == 0)
                        and not valid_face_meta[i].get("landmarks_rejected", False)
                    )

                # STEP 3b: Per-face 203-landmark extraction SECOND, seeded from refined kps_5.
                if face_requires_203:
                    any_face_extracted_203 = True
                    if std_produced_valid_203:
                        kps_203_local = kps_standard.copy()
                    else:
                        seed_kps5_for_203 = filtered_kpss_5[i]
                        owns_lm203_img = False
                        if use_cpu_roi_detection and frame_rgb is not None:
                            can_reuse_shared = (
                                shared_roi_bounds is not None
                                and shared_roi_gpu is not None
                                and bool(
                                    numpy.all(
                                        seed_kps5_for_203[:, 0]
                                        >= shared_roi_bounds[0] + 4
                                    )
                                    and numpy.all(
                                        seed_kps5_for_203[:, 0]
                                        <= shared_roi_bounds[2] - 4
                                    )
                                    and numpy.all(
                                        seed_kps5_for_203[:, 1]
                                        >= shared_roi_bounds[1] + 4
                                    )
                                    and numpy.all(
                                        seed_kps5_for_203[:, 1]
                                        <= shared_roi_bounds[3] - 4
                                    )
                                )
                            )
                            if can_reuse_shared and shared_roi_bounds is not None:
                                lm203_x1, lm203_y1 = (
                                    shared_roi_bounds[0],
                                    shared_roi_bounds[1],
                                )
                                lm203_img = shared_roi_gpu
                            else:
                                lm203_x1, lm203_y1, lm203_x2, lm203_y2 = (
                                    faceutil.compute_face_box_roi(
                                        int(frame_rgb.shape[0]),
                                        int(frame_rgb.shape[1]),
                                        bbox=current_bbox,
                                        kps=seed_kps5_for_203,
                                        scale=3.0,
                                        min_side=128,
                                    )
                                )
                                lm203_img = _upload_face_roi(
                                    lm203_x1, lm203_y1, lm203_x2, lm203_y2
                                )
                                owns_lm203_img = True
                            lm203_bbox = current_bbox.astype(numpy.float32, copy=True)
                            lm203_bbox[[0, 2]] -= lm203_x1
                            lm203_bbox[[1, 3]] -= lm203_y1
                            lm203_kps5 = seed_kps5_for_203.astype(
                                numpy.float32, copy=True
                            )
                            lm203_kps5[:, 0] -= lm203_x1
                            lm203_kps5[:, 1] -= lm203_y1
                            lm203_neighbors = []
                            for nb in neighbor_boxes_full:
                                shifted_nb = nb.astype(numpy.float32, copy=True)
                                shifted_nb[[0, 2]] -= lm203_x1
                                shifted_nb[[1, 3]] -= lm203_y1
                                lm203_neighbors.append(shifted_nb)
                        else:
                            lm203_x1, lm203_y1 = 0, 0
                            lm203_img = frame_tensor
                            lm203_bbox = current_bbox
                            lm203_kps5 = seed_kps5_for_203
                            lm203_neighbors = neighbor_boxes_full

                        lm203_kwargs: Dict[str, Any] = {
                            "detect_mode": "203",
                            "score": 0.5,
                            "use_mean_eyes": control.get(
                                "LandmarkMeanEyesToggle", False
                            ),
                            "from_points": True,
                        }
                        if lm203_neighbors:
                            lm203_kwargs["neighbor_bboxes"] = lm203_neighbors

                        _lm_203_5, lm_203, _ = (
                            self.main_window.function_worker.run_detect_landmark(
                                lm203_img, lm203_bbox, lm203_kps5, **lm203_kwargs
                            )
                        )
                        if owns_lm203_img:
                            del lm203_img

                        if len(lm_203) > 0:
                            kps_203_local = numpy.asarray(
                                lm_203, dtype=numpy.float32
                            ).copy()
                            if lm203_x1 or lm203_y1:
                                kps_203_local[:, 0] += lm203_x1
                                kps_203_local[:, 1] += lm203_y1
            finally:
                if shared_roi_gpu is not None:
                    del shared_roi_gpu

            filtered_kpss_203.append(kps_203_local)
            filtered_face_requested_203.append(bool(face_requires_203))

            # Refresh cached embedding if refined kps_5 moved meaningfully (>3px)
            # so StandardProcessor's identity match aligns with the refined face.
            if (
                frame_face_embeddings is not None
                and orig_face_idx not in refreshed_emb_indices
                and i < len(frame_face_embeddings[1])
            ):
                kps_shift = float(
                    numpy.mean(
                        numpy.linalg.norm(
                            filtered_kpss_5[i] - coarse_kps5_before_refine, axis=1
                        )
                    )
                )
                if kps_shift > 3.0:
                    updated_emb = _extract_embedding_for_face(
                        current_bbox, filtered_kpss_5[i]
                    )
                    if updated_emb is not None:
                        frame_face_embeddings[1][i] = updated_emb

            filtered_kpss.append(kps_standard)

        # Forward frame-level DEIMv2 head boxes (if hrffa ran) so YawNet in StandardProcessor
        # reuses them without running DEIMv2Wholebody49Head a second time.
        frame_head_bboxes = (
            head_bboxes.copy()
            if (head_bboxes is not None and len(head_bboxes) > 0)
            else None
        )
        yield
        if not stateless:
            self._last_frame_head_bboxes = frame_head_bboxes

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

        if any_face_extracted_203 and len(filtered_kpss_203) > 0:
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
                filtered_face_requested_203 = [
                    req
                    for req, keep in zip(filtered_face_requested_203, valid_mask)
                    if bool(keep)
                ]
                valid_face_meta = [
                    m for m, keep in zip(valid_face_meta, valid_mask) if bool(keep)
                ]
                if frame_face_embeddings is not None and len(
                    frame_face_embeddings[1]
                ) == len(valid_mask):
                    frame_face_embeddings = (
                        frame_face_embeddings[0],
                        [
                            e
                            for e, keep in zip(frame_face_embeddings[1], valid_mask)
                            if bool(keep)
                        ],
                    )
                    if not stateless:
                        self._last_frame_face_embeddings = frame_face_embeddings

        if frame_head_bboxes is not None and valid_face_meta:
            valid_face_meta[0]["head_bboxes"] = frame_head_bboxes.copy()
        if not stateless:
            self._last_frame_face_metadata = valid_face_meta

            # Update global tracker state for UI bounding box rendering
            detected_for_state = []
            if bboxes.shape[0] > 0:
                for i in range(len(bboxes)):
                    meta_i = valid_face_meta[i] if i < len(valid_face_meta) else {}
                    detected_for_state.append(
                        {
                            "bbox": bboxes[i],
                            "score": 1.0,
                            "track_id": meta_i.get("track_id"),
                            "locked_target_id": meta_i.get("locked_target_id"),
                            "match_status": meta_i.get("match_status", "unmatched"),
                            "match_score": meta_i.get("match_score", -1.0),
                            "landmarks_rejected": meta_i.get(
                                "landmarks_rejected", False
                            ),
                        }
                    )
            self.last_detected_faces = detected_for_state

        is_smoothing_enabled = (not stateless) and bool(
            control.get("KPSSmoothingEnableToggle", False)
        )

        # --- STEP 4: TRACK-KEYED TEMPORAL EMA SMOOTHING ---
        # Keyed strictly by stable track_id (never loop index) so swapped detection
        # order or single-frame flicker can NEVER blend two people into a midpoint.
        if is_smoothing_enabled:
            if frame_tensor is not None:
                img_h_for_kps, img_w_for_kps = (
                    int(frame_tensor.shape[1]),
                    int(frame_tensor.shape[2]),
                )
            elif frame_rgb is not None:
                img_h_for_kps, img_w_for_kps = (
                    int(frame_rgb.shape[0]),
                    int(frame_rgb.shape[1]),
                )
            else:
                img_h_for_kps, img_w_for_kps = 0, 0

            if isinstance(kpss_5, numpy.ndarray) and kpss_5.shape[0] > 0:
                kpss_5 = kpss_5.copy()
                n_faces = kpss_5.shape[0]

                new_smoothed_kps: Dict[Any, numpy.ndarray] = {}
                new_smoothed_dense_kps: Dict[Any, numpy.ndarray] = {}
                new_smoothed_dense_kps_203: Dict[Any, numpy.ndarray] = {}
                new_dense_kps_203_misses: Dict[Any, int] = {}
                seen_track_keys: set[Any] = set()

                valid_kpss = cast(numpy.ndarray, kpss)
                valid_kpss_203 = cast(numpy.ndarray, kpss_203)

                dense_kps_count = (
                    int(kpss.shape[0]) if isinstance(kpss, numpy.ndarray) else 0
                )
                has_dense_kps = dense_kps_count > 0
                if has_dense_kps:
                    valid_kpss = self._deep_copy_kps_array(valid_kpss)
                    kpss = valid_kpss

                dense_kps_203_count = (
                    int(kpss_203.shape[0]) if isinstance(kpss_203, numpy.ndarray) else 0
                )
                has_dense_kps_203 = dense_kps_203_count > 0
                if has_dense_kps_203:
                    valid_kpss_203 = self._deep_copy_kps_array(valid_kpss_203)
                    kpss_203 = valid_kpss_203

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

                    if (
                        _raw is None
                        or _raw.size == 0
                        or numpy.any(numpy.isnan(_raw))
                        or numpy.any(numpy.isinf(_raw))
                    ):
                        continue

                    meta_i = valid_face_meta[_i] if _i < len(valid_face_meta) else {}
                    if (
                        len(target_faces) > 0
                        and meta_i.get("match_status") == "unmatched"
                    ):
                        continue
                    tid_i = meta_i.get("track_id")
                    track_key: Any = (
                        f"tid_{tid_i}" if tid_i is not None else f"idx_{_i}"
                    )

                    _centroid_raw = numpy.mean(_raw, axis=0)
                    _face_w = max(1.0, float(bboxes[_i][2] - bboxes[_i][0]))
                    _face_h = max(1.0, float(bboxes[_i][3] - bboxes[_i][1]))
                    _max_jump = max(25.0, max(_face_w, _face_h) * 0.35)

                    _prev_kps = self._smoothed_kps.get(track_key)
                    _matched_prev = False
                    _jump_dist = 0.0
                    if _prev_kps is not None:
                        _centroid_prev = numpy.mean(_prev_kps, axis=0)
                        _jump_dist = float(
                            numpy.linalg.norm(_centroid_raw - _centroid_prev)
                        )
                        if _jump_dist <= _max_jump:
                            _matched_prev = True

                    face_req_203 = (
                        filtered_face_requested_203[_i]
                        if _i < len(filtered_face_requested_203)
                        else False
                    )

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
                        if _matched_prev and _prev_kps is not None:
                            seen_track_keys.add(track_key)
                            self._smoothed_track_missed[track_key] = 0
                            new_smoothed_kps[track_key] = _prev_kps
                            if track_key in self._smoothed_dense_kps:
                                new_smoothed_dense_kps[track_key] = (
                                    self._smoothed_dense_kps[track_key]
                                )
                            if (
                                face_req_203
                                and track_key in self._smoothed_dense_kps_203
                            ):
                                new_smoothed_dense_kps_203[track_key] = (
                                    self._smoothed_dense_kps_203[track_key]
                                )
                                new_dense_kps_203_misses[track_key] = (
                                    self._dense_kps_203_misses.get(track_key, 0)
                                )
                        continue

                    if _matched_prev and _prev_kps is not None:
                        base_alpha = control.get("KPSEmaAlphaSlider", 35) / 100.0
                        # Scale-normalized movement threshold (adapts across 4K close-ups and small faces)
                        _jump_thresh = max(8.0, 0.05 * max(_face_w, _face_h))
                        movement_factor = min(1.0, _jump_dist / _jump_thresh)
                        dynamic_alpha = base_alpha + movement_factor * (
                            1.0 - base_alpha
                        )

                        new_smoothed_kps[track_key] = (
                            dynamic_alpha * _raw + (1.0 - dynamic_alpha) * _prev_kps
                        )

                        if dense_kps_available:
                            dense_is_finite = (
                                isinstance(valid_kpss[_i], numpy.ndarray)
                                and valid_kpss[_i].size > 0
                                and numpy.isfinite(valid_kpss[_i]).all()
                            )
                            if dense_is_finite:
                                prev_dense = self._smoothed_dense_kps.get(track_key)
                                if (
                                    prev_dense is not None
                                    and prev_dense.shape == valid_kpss[_i].shape
                                ):
                                    new_smoothed_dense_kps[track_key] = (
                                        dynamic_alpha * valid_kpss[_i]
                                        + (1.0 - dynamic_alpha) * prev_dense
                                    )
                                else:
                                    new_smoothed_dense_kps[track_key] = valid_kpss[
                                        _i
                                    ].copy()
                            else:
                                prev_dense = self._smoothed_dense_kps.get(track_key)
                                if (
                                    prev_dense is not None
                                    and prev_dense.shape == valid_kpss[_i].shape
                                ):
                                    new_smoothed_dense_kps[track_key] = prev_dense

                        if has_dense_kps_203 and dense_kps_203_available:
                            if not face_req_203:
                                # Face did not request 203 landmarks: drop any stale 203
                                # history and keep zeros rather than fabricating a mesh.
                                valid_kpss_203[_i] = numpy.zeros(
                                    (203, 2), dtype=numpy.float32
                                )
                            else:
                                is_valid_203 = (
                                    isinstance(valid_kpss_203[_i], numpy.ndarray)
                                    and valid_kpss_203[_i].size > 0
                                    and numpy.isfinite(valid_kpss_203[_i]).all()
                                    and not numpy.all(valid_kpss_203[_i] == 0)
                                )
                                prev_203 = self._smoothed_dense_kps_203.get(track_key)
                                if is_valid_203:
                                    new_dense_kps_203_misses[track_key] = 0
                                    if (
                                        prev_203 is not None
                                        and prev_203.shape == valid_kpss_203[_i].shape
                                    ):
                                        if valid_kpss_203[_i].shape == (203, 2):
                                            # Keep eye/lip expression landmarks responsive so blinks
                                            # and speech stay snappy while rigid head contour stays smooth.
                                            alpha_vec = numpy.full(
                                                (203, 1),
                                                dynamic_alpha,
                                                dtype=numpy.float32,
                                            )
                                            alpha_expr = min(
                                                1.0, max(dynamic_alpha * 1.8, 0.65)
                                            )
                                            alpha_vec[list(self._EXPR_203_INDICES)] = (
                                                alpha_expr
                                            )
                                            new_smoothed_dense_kps_203[track_key] = (
                                                alpha_vec * valid_kpss_203[_i]
                                                + (1.0 - alpha_vec) * prev_203
                                            )
                                        else:
                                            new_smoothed_dense_kps_203[track_key] = (
                                                dynamic_alpha * valid_kpss_203[_i]
                                                + (1.0 - dynamic_alpha) * prev_203
                                            )
                                    else:
                                        new_smoothed_dense_kps_203[track_key] = (
                                            valid_kpss_203[_i].copy()
                                        )
                                elif prev_203 is not None:
                                    misses_203 = (
                                        self._dense_kps_203_misses.get(track_key, 0) + 1
                                    )
                                    if misses_203 <= self._MAX_203_MISS_FRAMES:
                                        # Translate previous 203 landmarks by kps_5 rigid delta
                                        # for brief misses instead of leaving stationary coordinates.
                                        delta_kps5 = numpy.mean(
                                            new_smoothed_kps[track_key] - _prev_kps,
                                            axis=0,
                                        )
                                        translated_203 = (prev_203 + delta_kps5).astype(
                                            numpy.float32, copy=False
                                        )
                                        new_smoothed_dense_kps_203[track_key] = (
                                            translated_203
                                        )
                                        new_dense_kps_203_misses[track_key] = misses_203
                                        valid_kpss_203[_i] = translated_203.copy()
                                    else:
                                        # Exceeded miss cap -> emit zeros so frame_edits falls
                                        # back cleanly to in-crop 203 detection without drift.
                                        valid_kpss_203[_i] = numpy.zeros(
                                            (203, 2), dtype=numpy.float32
                                        )
                    else:
                        # New track or large jump -> snap cleanly without midpoint blend
                        new_smoothed_kps[track_key] = _raw.copy()
                        if (
                            dense_kps_available
                            and isinstance(valid_kpss[_i], numpy.ndarray)
                            and valid_kpss[_i].size > 0
                            and numpy.isfinite(valid_kpss[_i]).all()
                        ):
                            new_smoothed_dense_kps[track_key] = valid_kpss[_i].copy()
                        if has_dense_kps_203 and dense_kps_203_available:
                            if not face_req_203:
                                valid_kpss_203[_i] = numpy.zeros(
                                    (203, 2), dtype=numpy.float32
                                )
                            elif (
                                isinstance(valid_kpss_203[_i], numpy.ndarray)
                                and valid_kpss_203[_i].size > 0
                                and numpy.isfinite(valid_kpss_203[_i]).all()
                                and not numpy.all(valid_kpss_203[_i] == 0)
                            ):
                                new_smoothed_dense_kps_203[track_key] = valid_kpss_203[
                                    _i
                                ].copy()
                                new_dense_kps_203_misses[track_key] = 0

                    # Write back deep-copied smoothed coordinates to the result arrays
                    seen_track_keys.add(track_key)
                    self._smoothed_track_missed[track_key] = 0
                    kpss_5[_i] = new_smoothed_kps[track_key].copy()
                    if dense_kps_available and track_key in new_smoothed_dense_kps:
                        valid_kpss[_i] = new_smoothed_dense_kps[track_key].copy()
                    if (
                        has_dense_kps_203
                        and dense_kps_203_available
                        and track_key in new_smoothed_dense_kps_203
                    ):
                        valid_kpss_203[_i] = new_smoothed_dense_kps_203[
                            track_key
                        ].copy()

                # Retain temporarily absent tracks within _KPS_TRACK_TTL so brief
                # 1..5 frame detection drops do not lose smoothing history.
                for prev_tk, prev_arr in self._smoothed_kps.items():
                    if prev_tk in seen_track_keys:
                        continue
                    missed = self._smoothed_track_missed.get(prev_tk, 0) + 1
                    if missed <= self._KPS_TRACK_TTL:
                        self._smoothed_track_missed[prev_tk] = missed
                        new_smoothed_kps[prev_tk] = prev_arr
                        if prev_tk in self._smoothed_dense_kps:
                            new_smoothed_dense_kps[prev_tk] = self._smoothed_dense_kps[
                                prev_tk
                            ]
                        if prev_tk in self._smoothed_dense_kps_203:
                            new_smoothed_dense_kps_203[prev_tk] = (
                                self._smoothed_dense_kps_203[prev_tk]
                            )
                            new_dense_kps_203_misses[prev_tk] = (
                                self._dense_kps_203_misses.get(prev_tk, 0)
                            )
                    else:
                        self._smoothed_track_missed.pop(prev_tk, None)

                # Update state for the next frame
                self._smoothed_kps = new_smoothed_kps
                self._smoothed_dense_kps = new_smoothed_dense_kps
                self._smoothed_dense_kps_203 = new_smoothed_dense_kps_203
                self._dense_kps_203_misses = new_dense_kps_203_misses

        # Clear state if smoothing is disabled to prevent stale data buildup
        elif not stateless:
            self._smoothed_kps.clear()
            self._smoothed_dense_kps.clear()
            self._smoothed_dense_kps_203.clear()
            self._dense_kps_203_misses.clear()
            self._smoothed_track_missed.clear()

        return FrameDetections(
            bboxes=bboxes,
            kpss_5=kpss_5,
            kpss=kpss,
            kpss_203=kpss_203,
            embeddings=frame_face_embeddings,
            face_metadata=valid_face_meta,
            head_bboxes=frame_head_bboxes,
            all_detected_bboxes=all_detected_bboxes,
            all_detected_kpss_5=all_detected_kpss_5,
        )
