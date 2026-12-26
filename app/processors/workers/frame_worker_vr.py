import gc
import math
import threading
import time
import traceback
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torchvision

from app.helpers.miscellaneous import (
    ParametersDict,
    build_target_face_display_names,
    draw_bounding_boxes_on_detected_faces,
    draw_head_yaw_ring_on_faces,
    get_grid_for_pasting,
    is_detected_face_eligible_for_matching,
    keypoints_adjustments,
    paint_landmarks_on_image,
    resolve_detector_input_size,
)
from app.helpers.vr_geometry import (
    VRGeometry,
    rays_to_frame_pixels,
    vr_rotation_matrix_np,
)
from app.helpers.vr_utils import EquirectangularConverter, PerspectiveConverter
from app.processors.utils import faceutil, platform_support
from app.processors.video_utils.vr_detection import (
    _is_duplicate_of_target_crop_bbox as _vr_is_duplicate_of_target_crop_bbox,
    _is_plausible_target_crop_bbox as _vr_is_plausible_target_crop_bbox,
    _is_valid_phase1_kps5 as _vr_is_valid_phase1_kps5,
    _pairwise_area_ratio as _vr_pairwise_area_ratio,
    _pairwise_containment as _vr_pairwise_containment,
    _tile_border_centrality_weight as _vr_tile_border_centrality_weight,
    _unpack_detect_bboxes_with_scores as _vr_unpack_detect_bboxes_with_scores,
    _vstack_bboxes as _vr_vstack_bboxes,
    project_frame_bbox_to_perspective_crop,
)
from .frame_worker_pipeline import ensure_target_face_kv_map

if TYPE_CHECKING:
    from app.ui.widgets import widget_components

    # Forward reference to the main FrameWorker orchestrator
    from .frame_worker import FrameWorker


class VRProcessor:
    """
    Handles all VR specific operations.
    Delegates back to the main FrameWorker for standard pipeline operations
    (swap_core, recognition, UI state) to guarantee thread safety.

    The mapping from frame pixels to directions on the viewing sphere is described
    by a VRGeometry built from the UI controls, so per-eye coverage (90°–360°) and
    the storage projection (equirectangular or fisheye) are both configurable.
    """

    def __init__(self, worker: "FrameWorker"):
        self.worker = worker

        # VR specific constants
        self.VR_PERSPECTIVE_RENDER_SIZE: int = 512
        self.VR_FOV_SCALE_FACTOR: float = 1.5

        # VR converter caches (VR-08 & Improvement K).  Keyed on the geometry, which
        # carries the frame size as well as the projection and coverage, so a change
        # to any of them rebuilds the converter.
        self._vr_converter: EquirectangularConverter | None = None
        self._vr_geometry: VRGeometry | None = None

        self._vr_p2e_converter: PerspectiveConverter | None = None
        self._vr_p2e_geometry: VRGeometry | None = None

        # VRAM Management: periodic CUDA allocator flush counter
        self._vr_processed_count: int = 0

        # Dirty-check cache for scaling transforms to prevent redundant recreations
        self._last_vr_scaling_control: dict[str, Any] | None = None

        # Last 203-pt landmarks extracted inside _process_single_vr_perspective_crop_multi
        # (used by ShowLandmarksEnableToggle to match 2D orange 203-pt overlay cascade)
        self._last_vr_crop_kps_203: np.ndarray | None = None

    @staticmethod
    def _build_vr_stitch_support_mask(
        raw_alpha_1hw: torch.Tensor,
        pad_radius: int = 2,
        ramp_radius: int = 2,
    ) -> torch.Tensor:
        """Build a P2E stitch support mask from the crop-space face alpha mask.

        Because ``processed_crop`` is already alpha-blended once with ``raw_alpha_1hw``
        in perspective space, passing ``raw_alpha_1hw`` directly to ``GetEquirecROI``
        would apply alpha a second time (effective weight ``alpha**2``), shrinking
        feathered face borders inward and exposing the original face outline.

        Instead, this returns a support mask that is strictly ``1.0`` across the
        entire face + feather region plus ``pad_radius`` pixels (covering bicubic
        resampling taps), then tapers smoothly to ``0.0`` over an outer ring in
        the unmodified background so the equirectangular background remains
        bit-identical outside the face.
        """
        support = (raw_alpha_1hw > 1e-3).to(dtype=torch.float32)
        h, w = int(support.shape[-2]), int(support.shape[-1])
        if h < 2 * ramp_radius + 1 or w < 2 * ramp_radius + 1:
            return support

        work = support.unsqueeze(0)  # (1, 1, H, W)
        total_dilate = pad_radius + ramp_radius
        if total_dilate > 0:
            k_dilate = 2 * total_dilate + 1
            work = torch.nn.functional.max_pool2d(
                work, kernel_size=k_dilate, stride=1, padding=total_dilate
            )
        if ramp_radius > 0:
            k_blur = 2 * ramp_radius + 1
            sigma = max(float(ramp_radius) * 0.5, 0.5)
            work = faceutil.gaussian_blur_fast(work, k_blur, sigma)
        return work.squeeze(0).clamp_(0.0, 1.0)

    @staticmethod
    def _rodrigues_np(axis_angle: np.ndarray) -> np.ndarray:
        """Compute a 3×3 rotation matrix from an axis-angle vector (Rodrigues formula).
        Pure numpy — no cv2 dependency needed for the VR bbox projection helper."""
        angle = float(np.linalg.norm(axis_angle))
        if angle < 1e-10:
            return np.eye(3, dtype=np.float64)
        k = axis_angle / angle
        K = np.array(
            [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
            dtype=np.float64,
        )
        return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)

    @staticmethod
    def _project_crop_bbox_to_frame(
        bbox_crop: np.ndarray,
        theta: float,
        phi: float,
        fov: float,
        crop_size: int,
        geometry: VRGeometry,
        is_left_eye: "bool | None",
    ) -> "np.ndarray | None":
        """Project a crop-space bounding box back to frame pixel coordinates.

        Samples 9 points (4 corners + 4 edge midpoints + centre) through the same
        forward rotation used by E2P, then takes the axis-aligned bounding box of
        the projected points.

        Returns (x1, y1, x2, y2) float32 in frame pixel space, or None if the
        resulting box is degenerate (<2 px on either side).
        """
        # Same longitude convention as E2P: frame-level for equirectangular,
        # eye-relative for a fisheye.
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

        sample_pts = [
            (x1_c, y1_c),
            (mx_c, y1_c),
            (x2_c, y1_c),
            (x1_c, my_c),
            (mx_c, my_c),
            (x2_c, my_c),
            (x1_c, y2_c),
            (mx_c, y2_c),
            (x2_c, y2_c),
        ]

        rays: np.ndarray = np.empty((len(sample_pts), 3), dtype=np.float32)
        for i, (u, v) in enumerate(sample_pts):
            px_norm = 2.0 * u / (crop_size - 1) - 1.0
            py_norm = 2.0 * v / (crop_size - 1) - 1.0
            d = np.array([1.0, w_len * px_norm, -w_len * py_norm], np.float64)
            rays[i] = R @ (d / np.linalg.norm(d))

        # Reuse the shared projection so the tiled detector's bboxes land exactly
        # where the crop was actually sampled from.
        x_px_t, y_px_t = rays_to_frame_pixels(
            torch.from_numpy(rays), geometry, is_left_eye
        )
        x_pxs = x_px_t.numpy()
        y_pxs = y_px_t.numpy()

        # VR-C7: clip projected bbox strictly to the addressed eye's bounds and
        # handle 360° horizontal seam wrap-around cleanly without spanning the frame.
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
            # Unwrap points around the projected bbox centre (index 4 = (mx_c, my_c))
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

    _unpack_detect_bboxes_with_scores = staticmethod(
        _vr_unpack_detect_bboxes_with_scores
    )
    _tile_border_centrality_weight = staticmethod(_vr_tile_border_centrality_weight)
    _pairwise_containment = staticmethod(_vr_pairwise_containment)
    _pairwise_area_ratio = staticmethod(_vr_pairwise_area_ratio)
    _is_plausible_target_crop_bbox = staticmethod(_vr_is_plausible_target_crop_bbox)
    _is_duplicate_of_target_crop_bbox = staticmethod(
        _vr_is_duplicate_of_target_crop_bbox
    )
    _is_valid_phase1_kps5 = staticmethod(_vr_is_valid_phase1_kps5)

    def _detect_faces_vr_tiled(
        self,
        equirect_converter: EquirectangularConverter,
        control: dict,
        geometry: VRGeometry,
        crop_size: int,
        stop_event: threading.Event | None = None,
        *,
        return_clipped: bool = False,
    ) -> Any:
        """Detect faces in a grid of undistorted perspective crops.

        Catches faces that are invisible to the frame-domain detector because of
        projection distortion (high elevation, near an eye's edge, or very large
        near-camera faces).

        Returns a list of float32 numpy arrays, each (5,) = [x1, y1, x2, y2, weighted_score]
        in frame pixel coordinates.
        """
        tile_fov = 90.0
        # The grid is derived from the geometry so it sweeps exactly the sphere the
        # frame actually covers, rather than a hardcoded full 360°×180°.
        tile_grid = geometry.tile_grid(tile_fov_deg=tile_fov)
        det_score = control["DetectorScoreSlider"] / 100.0
        found: list = []
        found_clipped: list[bool] = []

        for theta, phi in tile_grid:
            if stop_event is not None and stop_event.is_set():
                break
            is_left_eye = geometry.eye_of_theta(theta)
            tile_crop = equirect_converter.get_perspective_crop(
                tile_fov, theta, phi, crop_size, crop_size, is_left_eye=is_left_eye
            )
            if tile_crop is None or tile_crop.numel() == 0:
                continue

            # VR-Q3: near poles (|phi| > 60°), allow multi-angle detection in
            # perspective tile space when AutoRotationToggle is enabled.
            _tile_rot_angles = (
                [0, 90, 180, 270]
                if (abs(phi) > 60.0 and control.get("AutoRotationToggle", False))
                else [0]
            )
            _det_kwargs = dict(
                max_num=control["MaxFacesToDetectSlider"],
                score=det_score,
                input_size=resolve_detector_input_size(
                    control, str(control["DetectorModelSelection"])
                ),
                use_landmark_detection=False,
                landmark_detect_mode=control["LandmarkDetectModelSelection"],
                landmark_score=control["LandmarkDetectScoreSlider"] / 100.0,
                from_points=False,
                rotation_angles=_tile_rot_angles,
                use_mean_eyes=False,
                previous_detections=None,
                bypass_bytetrack=True,
            )
            try:
                _det_res = self.worker.function_worker.run_detect(
                    tile_crop,
                    control["DetectorModelSelection"],
                    return_scores=True,
                    **_det_kwargs,
                )
            except TypeError:
                _det_res = self.worker.function_worker.run_detect(
                    tile_crop,
                    control["DetectorModelSelection"],
                    **_det_kwargs,
                )

            bboxes_tile = self._unpack_detect_bboxes_with_scores(_det_res)
            if bboxes_tile.shape[0] == 0:
                continue

            for bbox_tile in bboxes_tile:
                eq_bbox = self._project_crop_bbox_to_frame(
                    bbox_tile[:4],
                    theta,
                    phi,
                    tile_fov,
                    crop_size,
                    geometry,
                    is_left_eye,
                )
                if eq_bbox is None:
                    continue
                base_score = float(bbox_tile[4]) if bboxes_tile.shape[1] >= 5 else 0.9
                centrality = self._tile_border_centrality_weight(bbox_tile, crop_size)
                found.append(
                    np.append(eq_bbox, base_score * centrality).astype(np.float32)
                )
                found_clipped.append(centrality < 1.0)

        if return_clipped:
            return found, found_clipped
        return found

    @staticmethod
    def _estimate_neighbor_kps5_from_bbox(bbox: np.ndarray) -> np.ndarray | None:
        """Estimate canonical 5-point landmarks from a projected neighbor crop bbox [x1,y1,x2,y2]."""
        arr = np.asarray(bbox, dtype=np.float32)
        if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
            return None
        x1, y1, x2, y2 = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
        w = x2 - x1
        h = y2 - y1
        if w < 4.0 or h < 4.0:
            return None
        return np.array(
            [
                [x1 + 0.30 * w, y1 + 0.36 * h],  # left eye
                [x1 + 0.70 * w, y1 + 0.36 * h],  # right eye
                [x1 + 0.50 * w, y1 + 0.55 * h],  # nose
                [x1 + 0.34 * w, y1 + 0.74 * h],  # left mouth
                [x1 + 0.66 * w, y1 + 0.74 * h],  # right mouth
            ],
            dtype=np.float32,
        )

    def _process_single_vr_perspective_crop_multi(
        self,
        perspective_crop_torch_rgb_uint8: torch.Tensor,
        target_face_button: "widget_components.TargetFaceCardButton | None",
        parameters_for_face: ParametersDict,
        control_global: dict[str, Any],
        kps_5_on_crop_param: np.ndarray,
        kps_all_on_crop_param: np.ndarray | None,
        swap_button_is_checked_global: bool,
        edit_button_is_checked_global: bool,
        eye_side_for_debug: str = "",
        kv_map_for_swap: dict[str, Any] | None = None,
        kps_203_on_crop_param: np.ndarray | None = None,
        yawnet_deg: float | None = None,
        precomputed_params_for_swap: dict[str, Any] | None = None,
        reuse_color_stats_ema: bool = False,
        neighbor_faces_kps5: list[np.ndarray] | None = None,
        vr_track_geo: tuple[float, float, float, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Processes a single perspective crop extracted from a VR frame.

        Returns:
            (processed_crop, swap_mask_1x512x512_float_or_None, persp_alpha_mask_1xHxW_or_None)
            The second element is only populated when self.worker.is_view_face_mask is True.
            The third element is the exact transformed face mask in crop space for P2E stitching.
        """
        self._last_vr_crop_kps_203 = None
        # VR-12 / VR-Q3: assert crop is square and non-empty (supports fixed 512/768/1024
        # as well as per-face "Auto" crop resolutions).
        crop_h, crop_w = (
            int(perspective_crop_torch_rgb_uint8.shape[-2]),
            int(perspective_crop_torch_rgb_uint8.shape[-1]),
        )
        assert crop_h == crop_w and crop_h > 0, (
            f"VR perspective crop must be square and non-empty, "
            f"got {perspective_crop_torch_rgb_uint8.shape}"
        )
        # Avoid eager .clone() so no-op crops keep identity (`is perspective_crop_torch_rgb_uint8`)
        # and bypass legacy full-frame P2E stitching (~2.6 GiB @ 8K).
        processed_crop_torch_rgb_uint8 = perspective_crop_torch_rgb_uint8
        if kps_5_on_crop_param is None or kps_5_on_crop_param.size == 0:
            return processed_crop_torch_rgb_uint8, None, None

        if not (swap_button_is_checked_global or edit_button_is_checked_global):
            return processed_crop_torch_rgb_uint8, None, None

        arcface_model_for_swap = self.worker.function_worker.get_arcface_model(
            parameters_for_face["SwapModelSelection"]
        )
        s_e_for_swap_np = None
        if swap_button_is_checked_global and target_face_button is not None:
            _vr_reaging_on = parameters_for_face.get("FaceReagingEnableToggle", False)
            _vr_aged_emb = getattr(target_face_button, "aged_input_embedding", {})
            if _vr_reaging_on and _vr_aged_emb:
                s_e_for_swap_np = _vr_aged_emb.get(arcface_model_for_swap)
            else:
                s_e_for_swap_np = target_face_button.assigned_input_embedding.get(
                    arcface_model_for_swap
                )
                if (
                    (
                        s_e_for_swap_np is None
                        or getattr(s_e_for_swap_np, "size", 0) == 0
                    )
                    and getattr(target_face_button, "assigned_input_faces", None)
                    and hasattr(
                        target_face_button, "calculate_assigned_input_embedding"
                    )
                ):
                    target_face_button.calculate_assigned_input_embedding()
                    s_e_for_swap_np = target_face_button.assigned_input_embedding.get(
                        arcface_model_for_swap
                    )
            if (
                s_e_for_swap_np is None
                or not isinstance(s_e_for_swap_np, np.ndarray)
                or s_e_for_swap_np.size == 0
                or np.isnan(s_e_for_swap_np).any()
                or np.isinf(s_e_for_swap_np).any()
            ):
                s_e_for_swap_np = None

        t_e_for_swap_np = (
            target_face_button.get_embedding(arcface_model_for_swap)
            if target_face_button
            else None
        )
        dfm_model_instance_local = None
        if (
            swap_button_is_checked_global
            and parameters_for_face["SwapModelSelection"] == "DeepFaceLive (DFM)"
        ):
            dfm_model_name = parameters_for_face["DFMModelSelection"]
            if dfm_model_name:
                dfm_model_instance_local = self.worker.models_processor.load_dfm_model(
                    dfm_model_name
                )

        s_e_for_swap_core = s_e_for_swap_np if swap_button_is_checked_global else None
        vr_swap_mask_for_compare: torch.Tensor | None = None
        stitch_alpha_mask: torch.Tensor | None = None

        # --- Early Exit for No-Op Swaps ---
        _is_dfm = parameters_for_face["SwapModelSelection"] == "DeepFaceLive (DFM)"
        _has_input = (s_e_for_swap_core is not None) or (
            _is_dfm and dfm_model_instance_local is not None
        )
        _force_swap = control_global.get("ForceSwapToggle", True)

        _should_run_pipeline = (
            swap_button_is_checked_global and (_has_input or _force_swap)
        ) or edit_button_is_checked_global

        if _should_run_pipeline:
            # VR-C2: extract 203-pt landmarks on the perspective crop when any
            # 203-dependent feature is enabled and current landmarks are not 203-pt.
            kps_203_on_crop = kps_203_on_crop_param
            if (
                kps_203_on_crop is None
                and kps_all_on_crop_param is not None
                and hasattr(kps_all_on_crop_param, "__len__")
                and len(kps_all_on_crop_param) == 203
            ):
                kps_203_on_crop = kps_all_on_crop_param

            _needs_203 = bool(
                parameters_for_face.get("FaceExpressionEnableBothToggle", False)
                or (
                    parameters_for_face.get("AutoMouthExpressionEnableToggle", False)
                    and parameters_for_face.get("AutoMouthRestoreModeSelection", "")
                    != "Face Parser Only"
                )
                or (
                    edit_button_is_checked_global
                    and any(
                        parameters_for_face.get(f, False)
                        for f in (
                            "FaceMakeupEnableToggle",
                            "HairMakeupEnableToggle",
                            "EyeBrowsMakeupEnableToggle",
                            "LipsMakeupEnableToggle",
                        )
                    )
                )
            )
            if _needs_203 and (
                kps_203_on_crop is None
                or not hasattr(kps_203_on_crop, "__len__")
                or len(kps_203_on_crop) != 203
            ):
                _pad_203 = int(crop_w * 0.025)
                _bbox_203 = np.array(
                    [_pad_203, _pad_203, crop_w - _pad_203, crop_h - _pad_203],
                    dtype=np.float32,
                )
                _, _lm_203, _ = self.worker.function_worker.run_detect_landmark(
                    img=perspective_crop_torch_rgb_uint8,
                    bbox=_bbox_203,
                    det_kpss=kps_5_on_crop_param,
                    detect_mode="203",
                    score=0.5,
                    from_points=True,
                    use_mean_eyes=control_global.get("LandmarkMeanEyesToggle", False),
                )
                if (
                    _lm_203 is not None
                    and hasattr(_lm_203, "__len__")
                    and len(_lm_203) == 203
                ):
                    kps_203_on_crop = _lm_203
                    # Smooth separately-extracted VR kps_203 using spherical EMA so
                    # expression landmarks stay temporally stable when landmark_mode != "203".
                    if (
                        control_global.get("KPSSmoothingEnableToggle", False)
                        and not getattr(self.worker, "is_single_frame", False)
                        and vr_track_geo is not None
                    ):
                        _seq_det_203 = getattr(
                            getattr(self.worker, "video_processor", None),
                            "sequential_detector",
                            None,
                        )
                        _smooth_203_fn = getattr(
                            _seq_det_203, "smooth_vr_crop_landmarks", None
                        )
                        if callable(_smooth_203_fn):
                            _kps_alpha_203 = max(
                                0.01,
                                min(
                                    1.0,
                                    float(control_global.get("KPSEmaAlphaSlider", 35))
                                    / 100.0,
                                ),
                            )
                            _raw_fn_203 = getattr(self.worker, "frame_number", -1)
                            _frame_arg_203 = (
                                int(_raw_fn_203)
                                if isinstance(_raw_fn_203, (int, np.integer))
                                and int(_raw_fn_203) >= 0
                                else None
                            )
                            _t_geo, _p_geo, _fov_geo, _rt_geo = vr_track_geo
                            _id_key_203 = (
                                str(getattr(target_face_button, "face_id", ""))
                                if target_face_button is not None
                                else None
                            )
                            try:
                                _sm_203 = _smooth_203_fn(
                                    f"{eye_side_for_debug}:203",
                                    _t_geo,
                                    _p_geo,
                                    kps_203_on_crop,
                                    _kps_alpha_203,
                                    frame_number=_frame_arg_203,
                                    fov=_fov_geo,
                                    crop_size=crop_w,
                                    rot_theta=_rt_geo,
                                    identity_key=_id_key_203 or None,
                                )
                                if isinstance(_sm_203, np.ndarray):
                                    kps_203_on_crop = _sm_203
                            except Exception as _ema203_err:
                                print(
                                    f"[WARN] VR kps_203 EMA smoothing failed: {_ema203_err}"
                                )

            if (
                kps_203_on_crop is not None
                and hasattr(kps_203_on_crop, "__len__")
                and len(kps_203_on_crop) == 203
            ):
                self._last_vr_crop_kps_203 = kps_203_on_crop

            source_kps = None
            if target_face_button:
                # 1. Prioritize assigned Input Faces
                if target_face_button.assigned_input_faces:
                    first_input_id = list(
                        target_face_button.assigned_input_faces.keys()
                    )[0]
                    store = target_face_button.assigned_input_faces[first_input_id]
                    source_kps = store.get("kps_5")
                # 2. Fallback to assigned Merged Embeddings
                elif (
                    hasattr(target_face_button, "assigned_merged_embeddings")
                    and target_face_button.assigned_merged_embeddings
                ):
                    first_embed_id = list(
                        target_face_button.assigned_merged_embeddings.keys()
                    )[0]
                    store = target_face_button.assigned_merged_embeddings[
                        first_embed_id
                    ]
                    source_kps = store.get("kps_5")

            raw_kps_5_on_crop = kps_5_on_crop_param.copy()
            kps_5_on_crop_param = keypoints_adjustments(
                kps_5_on_crop_param,
                cast(dict, parameters_for_face),
                source_kps=source_kps,  # type: ignore[arg-type]
            )
            if precomputed_params_for_swap is not None:
                _params_for_swap_vr = precomputed_params_for_swap
            else:
                _params_for_swap_vr = self.worker._apply_auto_mouth(
                    cast(dict, parameters_for_face),
                    target_face_button,
                    vr_crop_chw=perspective_crop_torch_rgb_uint8,  # already a focused face region
                    enable_iris=bool(_has_input and swap_button_is_checked_global),
                )
            if reuse_color_stats_ema:
                _params_for_swap_vr = (
                    _params_for_swap_vr.copy()
                    if hasattr(_params_for_swap_vr, "copy")
                    else dict(_params_for_swap_vr)
                )
                _params_for_swap_vr["_vr_reuse_color_stats_ema"] = True

            _swap_core_succeeded = True
            diag_mask_1x512x512_from_swap_core: torch.Tensor | None = None
            try:
                vr_swap_extra_kwargs: dict[str, Any] = {
                    "raw_kps_5": raw_kps_5_on_crop,
                }
                if neighbor_faces_kps5:
                    vr_swap_extra_kwargs["neighbor_faces_kps5"] = neighbor_faces_kps5
                (
                    swapped_face_512_torch_rgb_uint8,
                    comprehensive_mask_1x512x512_from_swap_core,
                    diag_mask_1x512x512_from_swap_core,
                ) = self.worker.swap_core(
                    perspective_crop_torch_rgb_uint8,
                    kps_5_on_crop_param,
                    kps=kps_all_on_crop_param,
                    kps_203=kps_203_on_crop,
                    s_e=s_e_for_swap_core,
                    t_e=t_e_for_swap_np,
                    parameters=_params_for_swap_vr,
                    control=control_global,
                    dfm_model_name=parameters_for_face["DFMModelSelection"],
                    is_perspective_crop=True,
                    kv_map=kv_map_for_swap,
                    yawnet_deg=yawnet_deg,
                    **vr_swap_extra_kwargs,
                )
            except Exception as e_swap_core:
                _swap_core_succeeded = False
                diag_mask_1x512x512_from_swap_core = None
                _err_msg = str(e_swap_core).lower()
                _oom_tokens = (
                    "out of memory",
                    "cudamalloc",
                    "failed to allocate memory",
                    "bfc_arena",
                    "available memory of",
                )
                _is_oom = isinstance(
                    e_swap_core, getattr(torch.cuda, "OutOfMemoryError", ())
                ) or any(tok in _err_msg for tok in _oom_tokens)
                if _is_oom:
                    print(
                        f"[ERROR] CUDA OOM in swap_core for VR crop {eye_side_for_debug} "
                        f"(skipping face): {e_swap_core}"
                    )
                    fw = getattr(self.worker, "function_worker", None)
                    if fw is not None and hasattr(fw, "request_ort_arena_shrink"):
                        try:
                            fw.request_ort_arena_shrink()
                        except Exception:
                            pass
                    if fw is not None and hasattr(fw, "safe_empty_cuda_cache"):
                        try:
                            fw.safe_empty_cuda_cache(run_gc=True)
                        except Exception:
                            pass
                    else:
                        gc.collect()
                        if torch.cuda.is_available() and torch.cuda.is_initialized():
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                    vp = getattr(self.worker, "video_processor", None)
                    mw = getattr(self.worker, "main_window", None)
                    now_t = time.monotonic()
                    last_t = (
                        getattr(vp, "_last_oom_toast_sec", 0.0)
                        if vp is not None
                        else 0.0
                    )
                    if mw is not None and (now_t - last_t) >= 10.0:
                        if vp is not None:
                            vp._last_oom_toast_sec = now_t
                        toast_sig = getattr(mw, "display_toast_signal", None)
                        if toast_sig is not None and hasattr(toast_sig, "emit"):
                            try:
                                toast_sig.emit(
                                    "VRAM Low (OOM)",
                                    "Skipped a VR face due to insufficient GPU memory. Lower VR crop size or worker threads if this persists.",
                                    "warning",
                                )
                            except Exception:
                                pass
                else:
                    print(
                        f"[ERROR] Error in swap_core for VR crop {eye_side_for_debug}: {e_swap_core}"
                    )
                    traceback.print_exc()
                # Bail out cleanly without unguarded GPU allocations or second tform/paste
                return perspective_crop_torch_rgb_uint8, None, None

            try:
                tform_persp_to_512template = self.worker.get_face_similarity_tform(
                    parameters_for_face["SwapModelSelection"], kps_5_on_crop_param
                )
                tform_persp_to_512template_unscaled = tform_persp_to_512template
                _alphaface_shrink = False

                # VR-C4 / N-H07: apply AlphaFace FaceScaleAmountSlider to the paste-back transform
                # whenever primary OR active compatible secondary swapper is AlphaFace.
                _vr_compat_arcface = frozenset(
                    {
                        "Inswapper128",
                        "AlphaFace",
                        "InStyleSwapper256 Version A",
                        "InStyleSwapper256 Version B",
                        "InStyleSwapper256 Version C",
                    }
                )
                _vr_primary_swap = parameters_for_face.get("SwapModelSelection")
                _vr_uses_alphaface = (_vr_primary_swap == "AlphaFace") or (
                    bool(parameters_for_face.get("SecondarySwapperEnableToggle", False))
                    and parameters_for_face.get(
                        "SecondarySwapModelSelection", "AlphaFace"
                    )
                    == "AlphaFace"
                    and _vr_primary_swap in _vr_compat_arcface
                )
                if _vr_uses_alphaface and parameters_for_face.get(
                    "FaceAdjEnableToggle", False
                ):
                    _alphaface_scale_val = 1.0 + (
                        float(parameters_for_face.get("FaceScaleAmountSlider", 0))
                        / 100.0
                    )
                    if (
                        _alphaface_scale_val > 1e-6
                        and abs(_alphaface_scale_val - 1.0) > 1e-6
                    ):
                        _inv_af_scale = 1.0 / _alphaface_scale_val
                        _inv_scale_matrix = np.array(
                            [
                                [_inv_af_scale, 0.0, 256.0 * (1.0 - _inv_af_scale)],
                                [0.0, _inv_af_scale, 256.0 * (1.0 - _inv_af_scale)],
                                [0.0, 0.0, 1.0],
                            ],
                            dtype=np.float32,
                        )
                        _scaled_params = _inv_scale_matrix @ np.asarray(
                            tform_persp_to_512template.params, dtype=np.float32
                        )

                        class _ScaledTform:
                            def __init__(self, params: np.ndarray):
                                self.params = params

                        tform_persp_to_512template = _ScaledTform(_scaled_params)
                        _alphaface_shrink = _alphaface_scale_val < 1.0

                # FW-PERF-5: use promoted instance-attribute transform for masks
                t512_mask = self.worker.t512_mask
                assert t512_mask is not None, (
                    "t512_mask must be initialized via set_scaling_transforms"
                )

                if (
                    comprehensive_mask_1x512x512_from_swap_core is None
                    or comprehensive_mask_1x512x512_from_swap_core.numel() == 0
                ):
                    # Fallback mask logic
                    persp_final_combined_mask_1x512x512_float_for_paste = (
                        t512_mask(
                            self.worker.get_border_mask(
                                cast(dict, parameters_for_face)
                            )[0]
                        ).float()
                        if swap_button_is_checked_global
                        else torch.zeros(
                            (1, 512, 512),
                            dtype=torch.float32,
                            device=perspective_crop_torch_rgb_uint8.device,
                        )
                    )
                    vr_swap_mask_for_compare = None
                else:
                    # Primary path (VR-C5: swap_core already multiplied border_mask
                    # before returning for is_perspective_crop=True — do not multiply twice)
                    persp_final_combined_mask_1x512x512_float_for_paste = (
                        comprehensive_mask_1x512x512_from_swap_core.float()
                    )
                    vr_swap_mask_for_compare = (
                        (
                            diag_mask_1x512x512_from_swap_core
                            if diag_mask_1x512x512_from_swap_core is not None
                            else comprehensive_mask_1x512x512_from_swap_core
                        )
                        if self.worker.is_view_face_mask
                        else None
                    )

                _, source_grid_normalized_xy_persp = get_grid_for_pasting(
                    tform_persp_to_512template,
                    crop_h,
                    crop_w,
                    512,
                    512,
                    perspective_crop_torch_rgb_uint8.device,
                )

                # Bug 5 fix: use align_corners=True to match the E2P/P2E projection convention.
                if _alphaface_shrink:
                    _, source_grid_mask_persp = get_grid_for_pasting(
                        tform_persp_to_512template_unscaled,
                        crop_h,
                        crop_w,
                        512,
                        512,
                        perspective_crop_torch_rgb_uint8.device,
                    )
                    unmasked_face_on_persp_float = torch.nn.functional.grid_sample(
                        swapped_face_512_torch_rgb_uint8.float().unsqueeze(0),
                        source_grid_normalized_xy_persp,
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=True,
                    ).squeeze(0)
                    transformed_mask_on_persp_1hw = torch.nn.functional.grid_sample(
                        persp_final_combined_mask_1x512x512_float_for_paste.unsqueeze(
                            0
                        ),
                        source_grid_mask_persp,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    ).squeeze(0)
                    pasted_face_on_persp_float = (
                        unmasked_face_on_persp_float * transformed_mask_on_persp_1hw
                    )
                else:
                    masked_swapped_face_to_paste_float = (
                        swapped_face_512_torch_rgb_uint8.float()
                        * persp_final_combined_mask_1x512x512_float_for_paste
                    )
                    packed_4ch = torch.cat(
                        (
                            masked_swapped_face_to_paste_float,
                            persp_final_combined_mask_1x512x512_float_for_paste,
                        ),
                        dim=0,
                    ).unsqueeze(0)
                    warped_4ch = torch.nn.functional.grid_sample(
                        packed_4ch,
                        source_grid_normalized_xy_persp,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    ).squeeze(0)
                    pasted_face_on_persp_float = warped_4ch[:3]
                    transformed_mask_on_persp_1hw = warped_4ch[3:4]
                # VR-Q1: build a dilated 1xHxW support mask for P2E stitch so the
                # already-blended crop is never alpha-blended a second time (alpha**2).
                stitch_alpha_mask = self._build_vr_stitch_support_mask(
                    transformed_mask_on_persp_1hw
                )
                blended_persp_crop_float = (
                    pasted_face_on_persp_float
                    + perspective_crop_torch_rgb_uint8.float()
                    * (1.0 - transformed_mask_on_persp_1hw)
                )
                # VR-Q2: round_() before byte() to eliminate truncation bias
                processed_crop_torch_rgb_uint8 = (
                    torch.clamp(blended_persp_crop_float, 0, 255).round_().byte()
                )

                if edit_button_is_checked_global:
                    _editor_positions = (
                        "Beginning",
                        "After First Restorer",
                        "After Second Restorer",
                        "After Texture Transfer",
                    )
                    _swap_core_ran_editor = (
                        _swap_core_succeeded
                        and bool(
                            parameters_for_face.get("FaceEditorEnableToggle", False)
                        )
                        and parameters_for_face.get(
                            "FaceEditorBeforeTypeSelection", "Beginning"
                        )
                        in _editor_positions
                    )
                    _needs_editor_fallback = (
                        bool(parameters_for_face.get("FaceEditorEnableToggle", False))
                        and not _swap_core_ran_editor
                    )
                    _needs_makeup = any(
                        parameters_for_face.get(f, False)
                        for f in (
                            "FaceMakeupEnableToggle",
                            "HairMakeupEnableToggle",
                            "EyeBrowsMakeupEnableToggle",
                            "LipsMakeupEnableToggle",
                        )
                    )
                    if _needs_editor_fallback:
                        processed_crop_torch_rgb_uint8 = (
                            self.worker.function_worker.swap_edit_face_core(
                                processed_crop_torch_rgb_uint8,
                                processed_crop_torch_rgb_uint8,
                                cast(dict, parameters_for_face),
                                control_global,
                                target_kps=raw_kps_5_on_crop,
                            )
                        )
                        stitch_alpha_mask = None
                    if _needs_makeup:
                        # Reuse already-extracted kps_203_on_crop instead of re-running full
                        # face detection on the perspective crop; fall back to FaceLandmark203
                        # (from_points=True, then from_points=False), and finally raw_kps_5_on_crop.
                        kps_for_makeup_on_crop = (
                            kps_203_on_crop
                            if (
                                kps_203_on_crop is not None
                                and isinstance(kps_203_on_crop, np.ndarray)
                                and kps_203_on_crop.shape == (203, 2)
                                and bool(np.isfinite(kps_203_on_crop).all())
                                and not np.all(kps_203_on_crop == 0)
                            )
                            else None
                        )
                        if kps_for_makeup_on_crop is None:
                            _pad_mk = int(crop_w * 0.025)
                            _bbox_mk = np.array(
                                [_pad_mk, _pad_mk, crop_w - _pad_mk, crop_h - _pad_mk],
                                dtype=np.float32,
                            )
                            _use_mean_mk = control_global.get(
                                "LandmarkMeanEyesToggle", False
                            )
                            _, _lm_mk_203, _ = (
                                self.worker.function_worker.run_detect_landmark(
                                    img=processed_crop_torch_rgb_uint8,
                                    bbox=_bbox_mk,
                                    det_kpss=raw_kps_5_on_crop,
                                    detect_mode="203",
                                    score=0.5,
                                    from_points=True,
                                    use_mean_eyes=_use_mean_mk,
                                )
                            )
                            if (
                                _lm_mk_203 is None
                                or not hasattr(_lm_mk_203, "__len__")
                                or len(_lm_mk_203) != 203
                            ):
                                _, _lm_mk_203, _ = (
                                    self.worker.function_worker.run_detect_landmark(
                                        img=processed_crop_torch_rgb_uint8,
                                        bbox=_bbox_mk,
                                        det_kpss=[],
                                        detect_mode="203",
                                        score=0.5,
                                        from_points=False,
                                        use_mean_eyes=_use_mean_mk,
                                    )
                                )
                            if (
                                _lm_mk_203 is not None
                                and hasattr(_lm_mk_203, "__len__")
                                and len(_lm_mk_203) == 203
                            ):
                                kps_for_makeup_on_crop = np.asarray(
                                    _lm_mk_203, dtype=np.float32
                                )
                            elif (
                                raw_kps_5_on_crop is not None
                                and isinstance(raw_kps_5_on_crop, np.ndarray)
                                and raw_kps_5_on_crop.size > 0
                            ):
                                kps_for_makeup_on_crop = raw_kps_5_on_crop
                        if (
                            kps_for_makeup_on_crop is not None
                            and kps_for_makeup_on_crop.size > 0
                        ):
                            processed_crop_torch_rgb_uint8 = (
                                self.worker.function_worker.swap_edit_face_core_makeup(
                                    processed_crop_torch_rgb_uint8,
                                    kps_for_makeup_on_crop,
                                    cast(dict, parameters_for_face),
                                    control_global,
                                )
                            )
                            stitch_alpha_mask = None
                _likeness_check_vr = getattr(
                    self.worker, "is_likeness_capture_active", None
                )
                if (
                    swap_button_is_checked_global
                    and _swap_core_succeeded
                    and _has_input
                    and target_face_button is not None
                    and callable(_likeness_check_vr)
                    and _likeness_check_vr(control_global)
                ):
                    self.worker.record_likeness_sample(
                        str(target_face_button.face_id),
                        processed_crop_torch_rgb_uint8,
                        kps_5_on_crop_param,
                        orig_img_chw=perspective_crop_torch_rgb_uint8,
                        orig_kps_5=raw_kps_5_on_crop,
                        swap_model_name=str(
                            parameters_for_face.get("SwapModelSelection", "")
                        ),
                    )
            except Exception as e_post:
                _err_msg_p = str(e_post).lower()
                _oom_tokens_p = (
                    "out of memory",
                    "cudamalloc",
                    "failed to allocate memory",
                    "bfc_arena",
                    "available memory of",
                )
                if isinstance(
                    e_post, getattr(torch.cuda, "OutOfMemoryError", ())
                ) or any(tok in _err_msg_p for tok in _oom_tokens_p):
                    fw = getattr(self.worker, "function_worker", None)
                    if fw is not None and hasattr(fw, "request_ort_arena_shrink"):
                        try:
                            fw.request_ort_arena_shrink()
                        except Exception:
                            pass
                    if fw is not None and hasattr(fw, "safe_empty_cuda_cache"):
                        try:
                            fw.safe_empty_cuda_cache(run_gc=True)
                        except Exception:
                            pass
                    else:
                        gc.collect()
                        if torch.cuda.is_available() and torch.cuda.is_initialized():
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                print(
                    f"[ERROR] Error in VR post-swap paste/edit for {eye_side_for_debug} "
                    f"(skipping face): {e_post}"
                )
                return perspective_crop_torch_rgb_uint8, None, None

        return (
            processed_crop_torch_rgb_uint8,
            vr_swap_mask_for_compare,
            stitch_alpha_mask,
        )

    def _build_vr_compare_image(
        self,
        vr_compare_crops: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    ) -> torch.Tensor | None:
        """Build side-by-side crop strips for VR Face Compare / Face Mask view."""
        imgs_to_vstack = []
        for original_chw, processed_chw, mask_1chw_float in vr_compare_crops:
            imgs_to_cat: list[torch.Tensor] = []
            if self.worker.is_view_face_compare:
                imgs_to_cat.append(original_chw)
                imgs_to_cat.append(processed_chw)
            elif not self.worker.is_view_face_mask:
                imgs_to_cat.append(processed_chw)
            if self.worker.is_view_face_mask and mask_1chw_float is not None:
                mask_display = torch.sub(1.0, mask_1chw_float.clamp(0.0, 1.0)).repeat(
                    3, 1, 1
                )
                if mask_display.shape[-2:] != processed_chw.shape[-2:]:
                    mask_display = torch.nn.functional.interpolate(
                        mask_display.unsqueeze(0),
                        size=processed_chw.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                mask_display = (
                    torch.mul(mask_display, 255.0).clamp(0.0, 255.0).type(torch.uint8)
                )
                imgs_to_cat.append(mask_display)
            if imgs_to_cat:
                imgs_to_vstack.append(torch.cat(imgs_to_cat, dim=2))
        if imgs_to_vstack:
            max_width = max(t.size(2) for t in imgs_to_vstack)
            padded = [
                torch.nn.functional.pad(t, (0, max_width - t.size(2), 0, 0))
                for t in imgs_to_vstack
            ]
            return torch.cat(padded, dim=1)
        return None

    @torch.no_grad()
    def process_frame_vr180(
        self,
        original_equirect_tensor_for_vr: torch.Tensor,
        img_numpy_rgb_uint8: np.ndarray | None,
        control: dict,
        stop_event: threading.Event,
    ) -> torch.Tensor:
        """
        Handles the specific logic for VR frames:
        - Whole-frame detection
        - Perspective cropping
        - Processing per crop
        - Stitching back
        """
        # FW-RACE-02 / M-03: read from snapshotted feeder state, falling back to Qt widgets only when absent
        swap_button_is_checked_global = (
            bool(control["swap_enabled"])
            if "swap_enabled" in control
            else self.worker.main_window.swapfacesButton.isChecked()
        )
        edit_button_is_checked_global = (
            bool(control["edit_enabled"])
            if "edit_enabled" in control
            else self.worker.main_window.editFacesButton.isChecked()
        )

        # How this frame's pixels map to directions: eye layout, storage projection
        # and per-eye coverage.  Everything downstream asks the geometry rather than
        # assuming the VR180 360°×180° special case.
        frame_h = int(original_equirect_tensor_for_vr.shape[1])
        frame_w = int(original_equirect_tensor_for_vr.shape[2])
        geometry = VRGeometry.from_control(
            control,
            frame_height=frame_h,
            frame_width=frame_w,
        )

        # VR-08: cache the EquirectangularConverter instance at worker level.
        # When the geometry is unchanged (common for video), reuse the cached
        # instance and update its image data in-place directly from GPU VRAM
        # (avoiding redundant CPU->GPU re-uploads).
        if self._vr_converter is None or self._vr_geometry != geometry:
            try:
                self._vr_converter = EquirectangularConverter(
                    original_equirect_tensor_for_vr,
                    device=self.worker.models_processor.device,
                    geometry=geometry,
                    copy_tensor=False,
                )
            except TypeError:
                self._vr_converter = EquirectangularConverter(
                    original_equirect_tensor_for_vr,
                    device=self.worker.models_processor.device,
                    geometry=geometry,
                )
            self._vr_geometry = geometry
        else:
            if isinstance(EquirectangularConverter, type) and isinstance(
                self._vr_converter, EquirectangularConverter
            ):
                # Phase 5: zero-copy frame pointer rebind (saves ~100 MB/worker @ 8K)
                self._vr_converter.update_frame(original_equirect_tensor_for_vr)
            else:
                # Fallback for test mocks/fakes
                self._vr_converter.equirect_tensor_cxhxw_rgb_uint8.copy_(
                    original_equirect_tensor_for_vr
                )
                self._vr_converter.e2p_instance._img_float = None
        equirect_converter = self._vr_converter
        assert equirect_converter is not None, (
            "VR converter must be initialized before use"
        )

        # VR-11: always use rotation_angles=[0] in VR mode — non-zero angles produce
        # geometrically invalid spherical coordinates.
        vr_rotation_angles = [0]

        # Improvement F / VR-Q3: read perspective crop resolution from UI (512/768/1024/Auto).
        _raw_crop_res = str(control.get("VR180CropResolutionSelection", "512")).strip()
        _auto_crop_res = _raw_crop_res.lower() == "auto"
        if _auto_crop_res:
            self.VR_PERSPECTIVE_RENDER_SIZE = 512
        else:
            try:
                self.VR_PERSPECTIVE_RENDER_SIZE = int(_raw_crop_res)
            except ValueError:
                self.VR_PERSPECTIVE_RENDER_SIZE = 512
        # VR-15: ensure scaling transforms are set for this resolution.
        # FW-PERF-07b: mirror the standard-path dirty-check so set_scaling_transforms
        # is not called on every VR frame when settings have not changed.
        _vr_scaling_keys = {
            k: control.get(k)
            for k in (
                "get_cropped_face_kpsTypeSelection",
                "original_face_128_384TypeSelection",
                "original_face_512TypeSelection",
                "UntransformTypeSelection",
                "ScalebackFrameTypeSelection",
                "expression_faceeditor_t256TypeSelection",
                "expression_faceeditor_backTypeSelection",
                "block_shiftTypeSelection",
                "AntialiasTypeSelection",
            )
        }
        _vr_scaling_keys["VR180CropResolutionSelection"] = (
            self.VR_PERSPECTIVE_RENDER_SIZE
        )
        if self._last_vr_scaling_control != _vr_scaling_keys:
            self.worker.set_scaling_transforms(control)
            self._last_vr_scaling_control = _vr_scaling_keys

        # Improvement D: in Both-Eyes mode, detect on each eye-half separately.
        # A standard VR180 SBS equirect is 2:1 (W=2H), so each half is square (H×H).
        # Detecting on each 1:1 half gives the detector 4× more pixels per face vs
        # letterboxing the full 2:1 equirect to 512×256.
        _eq_h = geometry.frame_height
        _eq_w = geometry.frame_width
        _aspect = _eq_w / max(_eq_h, 1)
        _do_per_eye_detect_tb = geometry.is_tb
        _do_per_eye_detect_sbs = geometry.is_sbs and _aspect >= 1.8

        _det_score = control["DetectorScoreSlider"] / 100.0
        _det_mode = control["DetectorModelSelection"]
        _det_input_size = resolve_detector_input_size(control, str(_det_mode))
        _det_max = control["MaxFacesToDetectSlider"]
        _lm_mode = control["LandmarkDetectModelSelection"]
        _lm_score = control["LandmarkDetectScoreSlider"] / 100.0
        _use_mean_eyes = control.get("LandmarkMeanEyesToggle", False)

        def _run_det(tensor, bypass_bytetrack=False):
            _det_kwargs = dict(
                max_num=_det_max,
                score=_det_score,
                input_size=_det_input_size,
                use_landmark_detection=False,
                landmark_detect_mode=_lm_mode,
                landmark_score=_lm_score,
                from_points=False,
                rotation_angles=vr_rotation_angles,
                use_mean_eyes=_use_mean_eyes,
                bypass_bytetrack=bypass_bytetrack,
            )
            try:
                _res = self.worker.function_worker.run_detect(
                    tensor,
                    _det_mode,
                    return_scores=True,
                    **_det_kwargs,
                )
            except TypeError:
                _res = self.worker.function_worker.run_detect(
                    tensor,
                    _det_mode,
                    **_det_kwargs,
                )
            return self._unpack_detect_bboxes_with_scores(_res)

        def _norm_bboxes(arr):
            if not isinstance(arr, np.ndarray):
                arr = np.array(arr)
            if arr.ndim == 1 and arr.shape[0] in (4, 5):
                arr = arr.reshape(1, -1)
            return arr

        # --- Strict Early Exit (No Targets in VR) ---
        # VR-C6: snapshot target_faces under shared video_processor.state_lock
        # (falling back to self.worker.lock), matching frame_worker_standard.py.
        _vp = getattr(self.worker, "video_processor", None)
        _state_lock = getattr(_vp, "state_lock", None) or self.worker.lock
        with _state_lock:
            target_faces_snapshot = dict(self.worker.main_window.target_faces)
            _dp = getattr(self.worker.main_window, "default_parameters", None)
            default_params_snapshot = (
                dict(_dp.data)
                if _dp is not None and hasattr(_dp, "data")
                else (dict(_dp) if isinstance(_dp, dict) else None)
            )

        show_bboxes = control.get(
            "ShowAllDetectedFacesBBoxToggle", False
        ) or control.get("ShowByteTrackBBoxToggle", False)

        # The entire detection phase (including tiles) must be sealed inside the 'else' branch.
        if len(target_faces_snapshot) == 0 and not show_bboxes:
            bboxes_eq_np = np.array([])
        else:
            if _do_per_eye_detect_tb:
                _half_h = original_equirect_tensor_for_vr.shape[1] // 2
                _top_tensor = original_equirect_tensor_for_vr[:, :_half_h, :]
                _bottom_tensor = original_equirect_tensor_for_vr[:, _half_h:, :]

                _bboxes_top = _norm_bboxes(_run_det(_top_tensor, bypass_bytetrack=True))
                _bboxes_bottom = _norm_bboxes(
                    _run_det(_bottom_tensor, bypass_bytetrack=True)
                )

                # Offset bottom-half y-coordinates into full-equirect space
                if _bboxes_bottom.ndim == 2 and _bboxes_bottom.shape[0] > 0:
                    _bboxes_bottom = _bboxes_bottom.copy()
                    _bboxes_bottom[:, 1] += _half_h
                    _bboxes_bottom[:, 3] += _half_h

                _pieces = []
                if _bboxes_top.ndim == 2 and _bboxes_top.shape[0] > 0:
                    _pieces.append(_bboxes_top)
                if _bboxes_bottom.ndim == 2 and _bboxes_bottom.shape[0] > 0:
                    _pieces.append(_bboxes_bottom)
                bboxes_eq_np = _vr_vstack_bboxes(_pieces) if _pieces else np.array([])
            elif _do_per_eye_detect_sbs:
                _half_w = original_equirect_tensor_for_vr.shape[2] // 2
                _left_tensor = original_equirect_tensor_for_vr[:, :, :_half_w]
                _right_tensor = original_equirect_tensor_for_vr[:, :, _half_w:]

                # bypass_bytetrack=True: per-eye detection uses half-width coordinate spaces,
                # which would corrupt the tracker's Kalman state if ByteTrack ran on both halves.
                _bboxes_left = _norm_bboxes(
                    _run_det(_left_tensor, bypass_bytetrack=True)
                )
                _bboxes_right = _norm_bboxes(
                    _run_det(_right_tensor, bypass_bytetrack=True)
                )

                # Offset right-half x-coordinates into full-equirect space
                if _bboxes_right.ndim == 2 and _bboxes_right.shape[0] > 0:
                    _bboxes_right = _bboxes_right.copy()
                    _bboxes_right[:, 0] += _half_w
                    _bboxes_right[:, 2] += _half_w

                _pieces = []
                if _bboxes_left.ndim == 2 and _bboxes_left.shape[0] > 0:
                    _pieces.append(_bboxes_left)
                if _bboxes_right.ndim == 2 and _bboxes_right.shape[0] > 0:
                    _pieces.append(_bboxes_right)
                bboxes_eq_np = _vr_vstack_bboxes(_pieces) if _pieces else np.array([])
            else:
                # Single Eye or non-2:1 equirect — detect on the full frame as before.
                # VR-C6: pass bypass_bytetrack=True so concurrent VR pool workers never
                # corrupt the shared ByteTrack Kalman state.
                bboxes_eq_np = _norm_bboxes(
                    _run_det(original_equirect_tensor_for_vr, bypass_bytetrack=True)
                )

            if not isinstance(bboxes_eq_np, np.ndarray):
                bboxes_eq_np = np.array(bboxes_eq_np)

            # FW-ROBUST-07: reshape 1-D bbox (e.g. single face returned as shape (4,) or (5,))
            if bboxes_eq_np.ndim == 1 and bboxes_eq_np.shape[0] in (4, 5):
                bboxes_eq_np = bboxes_eq_np.reshape(1, -1)

            # Improvement A: tiled perspective detection — catch faces missed by equirect
            if control.get("VR180TileDetectionToggle", False):
                try:
                    try:
                        _tile_res = self._detect_faces_vr_tiled(
                            equirect_converter,
                            control,
                            geometry,
                            min(512, self.VR_PERSPECTIVE_RENDER_SIZE),
                            stop_event=stop_event,
                            return_clipped=True,
                        )
                    except TypeError:
                        _tile_res = self._detect_faces_vr_tiled(
                            equirect_converter,
                            control,
                            geometry,
                            min(512, self.VR_PERSPECTIVE_RENDER_SIZE),
                            stop_event=stop_event,
                        )
                except Exception:
                    if (
                        hasattr(equirect_converter, "e2p_instance")
                        and equirect_converter.e2p_instance is not None
                    ):
                        equirect_converter.e2p_instance._img_float = None
                    raise
                if isinstance(_tile_res, tuple) and len(_tile_res) == 2:
                    _tile_bboxes, _tile_clipped = _tile_res
                else:
                    _tile_bboxes = _tile_res
                    _tile_clipped = [False] * len(_tile_bboxes) if _tile_bboxes else []
                if _tile_bboxes:
                    _tile_arr = np.array(_tile_bboxes, dtype=np.float32)
                    _clipped_arr = np.asarray(_tile_clipped, dtype=bool)
                    if _tile_arr.ndim == 1 and _tile_arr.shape[0] in (4, 5):
                        _tile_arr = _tile_arr.reshape(1, -1)
                    if _clipped_arr.shape[0] != _tile_arr.shape[0]:
                        _clipped_arr = np.zeros(_tile_arr.shape[0], dtype=bool)
                    if _tile_arr.ndim == 2 and _tile_arr.shape[0] > 0:
                        _tile_boxes_t = torch.from_numpy(
                            _tile_arr[:, :4].astype(np.float32, copy=False)
                        )

                        # Step 1 — intra-tile NMS on CPU (no CUDA H2D/D2H sync for tiny arrays):
                        # the same face is often detected by multiple overlapping tiles (90° FOV
                        # with 60° spacing gives 30° of overlap).
                        if _tile_arr.shape[0] > 1:
                            _t_scores = (
                                torch.from_numpy(
                                    _tile_arr[:, 4].astype(np.float32, copy=False)
                                ).clamp(min=1e-6)
                                if _tile_arr.shape[1] >= 5
                                else (
                                    (_tile_boxes_t[:, 2] - _tile_boxes_t[:, 0])
                                    * (_tile_boxes_t[:, 3] - _tile_boxes_t[:, 1])
                                ).clamp(min=0.0)
                            )
                            _t_keep = torchvision.ops.nms(
                                _tile_boxes_t, _t_scores, iou_threshold=0.35
                            ).numpy()
                            _tile_arr = _tile_arr[_t_keep]
                            _clipped_arr = _clipped_arr[_t_keep]
                            _tile_boxes_t = torch.from_numpy(
                                _tile_arr[:, :4].astype(np.float32, copy=False)
                            )
                            # Suppress border-clipped edge fragments (cont >= 0.65) or
                            # comparable-scale nested duplicates (area_ratio >= 0.25, cont >= 0.80)
                            if _tile_arr.shape[0] > 1:
                                _cont = self._pairwise_containment(
                                    _tile_boxes_t, _tile_boxes_t
                                ).numpy()
                                _scale_ratio = self._pairwise_area_ratio(
                                    _tile_boxes_t, _tile_boxes_t
                                ).numpy()
                                _kept_idx: list[int] = []
                                for _ci in range(_tile_arr.shape[0]):
                                    if any(
                                        (_clipped_arr[_ci] and _cont[_ci, _ki] >= 0.65)
                                        or (
                                            _scale_ratio[_ci, _ki] >= 0.25
                                            and _cont[_ci, _ki] >= 0.80
                                        )
                                        for _ki in _kept_idx
                                    ):
                                        continue
                                    _kept_idx.append(_ci)
                                _tile_arr = _tile_arr[_kept_idx]
                                _clipped_arr = _clipped_arr[_kept_idx]
                                _tile_boxes_t = torch.from_numpy(
                                    _tile_arr[:, :4].astype(np.float32, copy=False)
                                )

                        # Step 2 — suppress tile detections that already have a
                        # corresponding equirect detection (IoU >= 0.35, border-clipped
                        # containment >= 0.65, or comparable-scale containment >= 0.80).
                        if bboxes_eq_np.ndim == 2 and bboxes_eq_np.shape[0] > 0:
                            _eq_boxes_t = torch.from_numpy(
                                bboxes_eq_np[:, :4].astype(np.float32, copy=False)
                            )
                            _iou_tile_vs_eq = torchvision.ops.box_iou(
                                _tile_boxes_t, _eq_boxes_t
                            )
                            _cont_tile_vs_eq = self._pairwise_containment(
                                _tile_boxes_t, _eq_boxes_t
                            )
                            _scale_tile_vs_eq = self._pairwise_area_ratio(
                                _tile_boxes_t, _eq_boxes_t
                            )
                            _clipped_t = torch.from_numpy(_clipped_arr)[:, None]
                            _nested_dup = (_clipped_t & (_cont_tile_vs_eq >= 0.65)) | (
                                (_scale_tile_vs_eq >= 0.25) & (_cont_tile_vs_eq >= 0.80)
                            )
                            _novel_mask = (
                                (_iou_tile_vs_eq.max(dim=1).values < 0.35)
                                & (~_nested_dup.any(dim=1))
                            ).numpy()
                            _novel_tile = _tile_arr[_novel_mask]
                            if _novel_tile.shape[0] > 0:
                                # Pad score column with 0.9 default where missing
                                _n_cols = max(
                                    bboxes_eq_np.shape[1], _novel_tile.shape[1]
                                )
                                if bboxes_eq_np.shape[1] < _n_cols:
                                    bboxes_eq_np = np.hstack(
                                        [
                                            bboxes_eq_np,
                                            np.full(
                                                (
                                                    bboxes_eq_np.shape[0],
                                                    _n_cols - bboxes_eq_np.shape[1],
                                                ),
                                                0.9,
                                                dtype=np.float32,
                                            ),
                                        ]
                                    )
                                if _novel_tile.shape[1] < _n_cols:
                                    _novel_tile = np.hstack(
                                        [
                                            _novel_tile,
                                            np.full(
                                                (
                                                    _novel_tile.shape[0],
                                                    _n_cols - _novel_tile.shape[1],
                                                ),
                                                0.9,
                                                dtype=np.float32,
                                            ),
                                        ]
                                    )
                                bboxes_eq_np = np.vstack([bboxes_eq_np, _novel_tile])
                        else:
                            # No equirect detections at all — use all (intra-NMS'd) tile bboxes
                            bboxes_eq_np = _tile_arr

        # VR-03 / Bug 2 fix: IoU-NMS using detector confidence score when available,
        # falling back to bbox area only when scores are not present.
        try:
            if bboxes_eq_np.ndim == 2 and bboxes_eq_np.shape[0] > 1:
                _boxes_t = torch.from_numpy(
                    bboxes_eq_np[:, :4].astype(np.float32, copy=False)
                )
                if bboxes_eq_np.shape[1] >= 5:
                    # Use detector confidence score — keeps the highest-confidence detection
                    _scores_t = torch.from_numpy(
                        bboxes_eq_np[:, 4].astype(np.float32, copy=False)
                    ).clamp(min=1e-6)
                else:
                    # Fall back to area when no confidence score column is present
                    _scores_t = (
                        (_boxes_t[:, 2] - _boxes_t[:, 0])
                        * (_boxes_t[:, 3] - _boxes_t[:, 1])
                    ).clamp(min=0.0)
                _keep = torchvision.ops.nms(_boxes_t, _scores_t, iou_threshold=0.5)
                bboxes_eq_np = bboxes_eq_np[_keep.numpy()]
        except Exception:
            if (
                hasattr(equirect_converter, "e2p_instance")
                and equirect_converter.e2p_instance is not None
            ):
                equirect_converter.e2p_instance._img_float = None
            raise

        if len(bboxes_eq_np) == 0:
            if (
                hasattr(equirect_converter, "e2p_instance")
                and equirect_converter.e2p_instance is not None
            ):
                equirect_converter.e2p_instance._img_float = None
            return original_equirect_tensor_for_vr

        # VR-MIRROR: in Both-Eyes mode, if a face is detected on one eye side but not
        # the other, synthesize a mirrored bbox on the missing side using the same
        # relative position and size. This prevents one-eye-only swaps when the detector
        # fires on one half but not the other due to marginal confidence or rendering
        # differences between the two stereo views.
        # Only applies to Both-Eyes mode (not to a single-view frame).
        if geometry.both_eyes and bboxes_eq_np.ndim == 2 and bboxes_eq_np.shape[0] > 0:
            _mirrored_bboxes: list[np.ndarray] = []
            if geometry.is_tb:
                _half_h = float(geometry.eye_height)
                _frame_h = float(geometry.frame_height)
                _cy = (bboxes_eq_np[:, 1] + bboxes_eq_np[:, 3]) / 2.0
                _is_top = _cy < _half_h
                for _i in range(len(bboxes_eq_np)):
                    _b = bboxes_eq_np[_i]
                    _tol = max(_b[2] - _b[0], _b[3] - _b[1]) * 0.5
                    if _is_top[_i]:
                        _my1 = float(np.clip(_b[1] + _half_h, _half_h, _frame_h))
                        _my2 = float(np.clip(_b[3] + _half_h, _half_h, _frame_h))
                        _other_mask = ~_is_top
                    else:
                        _my1 = float(np.clip(_b[1] - _half_h, 0.0, _half_h))
                        _my2 = float(np.clip(_b[3] - _half_h, 0.0, _half_h))
                        _other_mask = _is_top
                    if _my2 <= _my1:
                        continue
                    _mcx = (_b[0] + _b[2]) / 2.0
                    _mcy = (_my1 + _my2) / 2.0
                    _found = False
                    for _j in np.where(_other_mask)[0]:
                        _ocx = (bboxes_eq_np[_j, 0] + bboxes_eq_np[_j, 2]) / 2.0
                        _ocy = (bboxes_eq_np[_j, 1] + bboxes_eq_np[_j, 3]) / 2.0
                        if abs(_ocx - _mcx) < _tol and abs(_ocy - _mcy) < _tol:
                            _found = True
                            break
                    if not _found:
                        _mb = _b.copy()
                        _mb[1] = _my1
                        _mb[3] = _my2
                        _mirrored_bboxes.append(_mb)
            else:
                _half_w = float(geometry.eye_width)
                _frame_w = float(geometry.frame_width)
                _cx = (bboxes_eq_np[:, 0] + bboxes_eq_np[:, 2]) / 2.0
                _is_left = _cx < _half_w
                for _i in range(len(bboxes_eq_np)):
                    _b = bboxes_eq_np[_i]
                    _tol = max(_b[2] - _b[0], _b[3] - _b[1]) * 0.5
                    if _is_left[_i]:
                        _mx1 = float(np.clip(_b[0] + _half_w, _half_w, _frame_w))
                        _mx2 = float(np.clip(_b[2] + _half_w, _half_w, _frame_w))
                        _other_mask = ~_is_left
                    else:
                        _mx1 = float(np.clip(_b[0] - _half_w, 0.0, _half_w))
                        _mx2 = float(np.clip(_b[2] - _half_w, 0.0, _half_w))
                        _other_mask = _is_left
                    if _mx2 <= _mx1:
                        continue
                    _mcx = (_mx1 + _mx2) / 2.0
                    _mcy = (_b[1] + _b[3]) / 2.0
                    _found = False
                    for _j in np.where(_other_mask)[0]:
                        _ocx = (bboxes_eq_np[_j, 0] + bboxes_eq_np[_j, 2]) / 2.0
                        _ocy = (bboxes_eq_np[_j, 1] + bboxes_eq_np[_j, 3]) / 2.0
                        if abs(_ocx - _mcx) < _tol and abs(_ocy - _mcy) < _tol:
                            _found = True
                            break
                    if not _found:
                        _mb = _b.copy()
                        _mb[0] = _mx1
                        _mb[2] = _mx2
                        _mirrored_bboxes.append(_mb)
            if _mirrored_bboxes:
                bboxes_eq_np = np.vstack([bboxes_eq_np, np.array(_mirrored_bboxes)])

        # VR-07: use list of namedtuple-style tuples instead of a string-keyed dict
        # to avoid string allocation for each face and simplify downstream iteration
        processed_perspective_crops_details = []  # each entry: (eye_side, tensor, theta, phi, fov)
        analyzed_faces_for_vr = []
        # Crops for detected faces that had no matching target — shown as-is in compare/mask mode
        unmatched_compare_crops: list[torch.Tensor] = []
        compare_mode_vr_early = (
            self.worker.is_view_face_mask or self.worker.is_view_face_compare
        )

        # Phase 1: extract all perspective crops and run landmark detection.
        # Failures are kept (kps_on_crop=None) so Phase 2 can attempt to fill them
        # from the partner eye view before discarding.
        _crop_landmark_results: list[dict] = []
        try:
            for bbox_idx, bbox_eq_single in enumerate(bboxes_eq_np):
                if stop_event.is_set():
                    break

                theta, phi = equirect_converter.calculate_theta_phi_from_bbox(
                    bbox_eq_single
                )
                _is_left_eye = geometry.eye_of_pixel(
                    (float(bbox_eq_single[0]) + float(bbox_eq_single[2])) / 2.0,
                    (float(bbox_eq_single[1]) + float(bbox_eq_single[3])) / 2.0,
                )
                # None = the frame holds a single view, so there is no side to name.
                original_eye_side = (
                    "single" if _is_left_eye is None else ("L" if _is_left_eye else "R")
                )

                # VR-13: use renamed VR_FOV_SCALE_FACTOR (was VR_DYNAMIC_FOV_PADDING_FACTOR)
                # The angular size (including the equirectangular latitude-compression
                # correction, which a fisheye does not need) is computed by the geometry.
                angular_width_deg, angular_height_deg = geometry.bbox_angular_size_deg(
                    bbox_eq_single, phi
                )
                # Improvement C: use VR180MaxFOVSlider instead of the previous hard-cap of
                # 100°.  Near-camera faces can subtend >100° and were being clipped.
                _vr_max_fov = float(control.get("VR180MaxFOVSlider", 120))
                dynamic_fov_for_crop = float(
                    np.clip(
                        max(angular_width_deg, angular_height_deg)
                        * self.VR_FOV_SCALE_FACTOR,
                        15.0,
                        _vr_max_fov,
                    )
                )

                # VR-Q3: per-face "Auto" crop resolution adapts to local angular density
                if _auto_crop_res:
                    _deg_per_px = geometry.coverage_deg / max(
                        1.0, float(geometry.eye_pixel_span(_is_left_eye))
                    )
                    crop_size = max(
                        512,
                        min(
                            1024,
                            int(
                                round(
                                    (dynamic_fov_for_crop / max(_deg_per_px, 1e-6))
                                    / 64.0
                                )
                                * 64
                            ),
                        ),
                    )
                else:
                    crop_size = self.VR_PERSPECTIVE_RENDER_SIZE

                face_crop_tensor = equirect_converter.get_perspective_crop(
                    dynamic_fov_for_crop,
                    theta,
                    phi,
                    crop_size,
                    crop_size,
                    is_left_eye=_is_left_eye,
                )
                if face_crop_tensor is None or face_crop_tensor.numel() == 0:
                    continue

                # Landmark detection on the perspective crop using the projected
                # face bbox (and any same-eye neighbor bboxes) instead of a full-crop
                # dummy box so embracing neighbors cannot hijack landmark alignment.
                padding = int(crop_size * 0.025)
                fallback_bbox_on_crop = np.array(
                    [padding, padding, crop_size - padding, crop_size - padding],
                    dtype=np.float32,
                )
                projected_crop_bbox = project_frame_bbox_to_perspective_crop(
                    bbox_eq_single,
                    theta,
                    phi,
                    dynamic_fov_for_crop,
                    crop_size,
                    geometry,
                    _is_left_eye,
                )
                used_projected_bbox = self._is_plausible_target_crop_bbox(
                    projected_crop_bbox, crop_size
                )
                target_bbox_on_crop = (
                    projected_crop_bbox
                    if used_projected_bbox
                    else fallback_bbox_on_crop
                )

                neighbor_crop_bboxes: list[np.ndarray] = []
                for other_idx, other_eq_bbox in enumerate(bboxes_eq_np):
                    if other_idx == bbox_idx:
                        continue
                    other_is_left = geometry.eye_of_pixel(
                        (float(other_eq_bbox[0]) + float(other_eq_bbox[2])) / 2.0,
                        (float(other_eq_bbox[1]) + float(other_eq_bbox[3])) / 2.0,
                    )
                    if other_is_left != _is_left_eye:
                        continue
                    nb_proj = project_frame_bbox_to_perspective_crop(
                        other_eq_bbox,
                        theta,
                        phi,
                        dynamic_fov_for_crop,
                        crop_size,
                        geometry,
                        _is_left_eye,
                    )
                    if nb_proj is not None and (
                        not used_projected_bbox
                        or not self._is_duplicate_of_target_crop_bbox(
                            nb_proj, target_bbox_on_crop
                        )
                    ):
                        neighbor_crop_bboxes.append(nb_proj)

                lm_call_kwargs: dict[str, Any] = {
                    "use_mean_eyes": control.get("LandmarkMeanEyesToggle", False),
                }
                if neighbor_crop_bboxes:
                    lm_call_kwargs["neighbor_bboxes"] = neighbor_crop_bboxes

                kpss_5_crop_list, kpss_crop_list, _ = (
                    self.worker.function_worker.run_detect_landmark(
                        img=face_crop_tensor,
                        bbox=target_bbox_on_crop,
                        det_kpss=[],
                        detect_mode=control["LandmarkDetectModelSelection"],
                        score=control["LandmarkDetectScoreSlider"] / 100.0,
                        from_points=False,
                        **lm_call_kwargs,
                    )
                )

                kpss_5_crop = [kpss_5_crop_list] if len(kpss_5_crop_list) > 0 else []
                kpss_crop = [kpss_crop_list] if len(kpss_crop_list) > 0 else []

                # FW-BUG-07: fixed check — kpss_crop is a list not ndarray; use truthiness
                landmark_ok = (
                    isinstance(kpss_5_crop, np.ndarray)
                    and kpss_5_crop.shape[0] > 0
                    or isinstance(kpss_5_crop, list)
                    and len(kpss_5_crop) > 0
                )
                if landmark_ok and not self._is_valid_phase1_kps5(
                    kpss_5_crop[0],
                    crop_size,
                    target_bbox_on_crop,
                    neighbor_crop_bboxes,
                ):
                    landmark_ok = False
                _crop_landmark_results.append(
                    {
                        "theta": theta,
                        "phi": phi,
                        "bbox_eq": bbox_eq_single,
                        "original_eye_side": original_eye_side,
                        "is_left_eye": _is_left_eye,
                        "face_crop_tensor": face_crop_tensor,
                        "fov_used_for_crop": dynamic_fov_for_crop,
                        "crop_size": crop_size,
                        "target_bbox_on_crop": target_bbox_on_crop,
                        "kps_on_crop": kpss_5_crop[0] if landmark_ok else None,
                        "kps_all_on_crop": (
                            kpss_crop[0] if (landmark_ok and kpss_crop) else None
                        ),
                        "neighbor_crop_bboxes": neighbor_crop_bboxes,
                    }
                )
        finally:
            # VR-Q2 / MEM-03: always release cached float32 equirect (~354 MB/worker at 8K)
            # when Phase 1 finishes or raises, before swap_core and P2E run.
            if (
                hasattr(equirect_converter, "e2p_instance")
                and equirect_converter.e2p_instance is not None
            ):
                equirect_converter.e2p_instance._img_float = None

        # Improvement I / VR-LANDMARK-MIRROR:
        # Step 1: for faces that failed landmark detection, retry with a reduced
        # score threshold (half of user setting) before falling back to stereo copy.
        # This avoids importing wrong-eye keypoints when the face is clearly present
        # in the crop but the detector is marginally below threshold.
        _lm_score_orig = control["LandmarkDetectScoreSlider"] / 100.0
        _lm_score_retry = max(0.05, _lm_score_orig * 0.5)
        _lm_detect_mode = control["LandmarkDetectModelSelection"]
        _lm_use_mean = control.get("LandmarkMeanEyesToggle", False)
        for _fd in _crop_landmark_results:
            if _fd["kps_on_crop"] is not None:
                continue
            _cs = _fd["face_crop_tensor"].shape[-1]
            _pad = int(_cs * 0.025)
            _dummy_bb = np.array([_pad, _pad, _cs - _pad, _cs - _pad])
            _r5, _rall, _ = self.worker.function_worker.run_detect_landmark(
                img=_fd["face_crop_tensor"],
                bbox=_dummy_bb,
                det_kpss=[],
                detect_mode=_lm_detect_mode,
                score=_lm_score_retry,
                from_points=False,
                use_mean_eyes=_lm_use_mean,
            )
            if len(_r5) > 0 and self._is_valid_phase1_kps5(
                _r5,
                _cs,
                _fd.get("target_bbox_on_crop", _dummy_bb),
                _fd.get("neighbor_crop_bboxes", []),
            ):
                _fd["kps_on_crop"] = _r5
                _fd["kps_all_on_crop"] = _rall if len(_rall) > 0 else None

        def _angular_diff_deg(a: float, b: float) -> float:
            if getattr(geometry, "wraps_longitude", False):
                return abs((a - b + 180.0) % 360.0 - 180.0)
            return abs(a - b)

        # Step 2: VR-LANDMARK-MIRROR (VR-Q4) — if a face crop still has no landmarks
        # but the partner eye view succeeded, reuse those keypoints (rescaled across
        # differing Auto crop_size values). Widen horizontal disparity tolerance to
        # 12.0° and adapt vertical epipolar tolerance to close-up off-axis geometry.
        if geometry.both_eyes:
            _kps_candidates: list[tuple[float, float, bool | None, int, Any, Any]] = []
            for _fd in _crop_landmark_results:
                if _fd["kps_on_crop"] is not None:
                    _src_cs = int(
                        _fd.get("crop_size") or _fd["face_crop_tensor"].shape[-1]
                    )
                    _kps_candidates.append(
                        (
                            _fd["theta"],
                            _fd["phi"],
                            _fd["is_left_eye"],
                            _src_cs,
                            _fd["kps_on_crop"],
                            _fd["kps_all_on_crop"],
                        )
                    )
            for _fd in _crop_landmark_results:
                if _fd["kps_on_crop"] is None:
                    _mir_theta = geometry.partner_theta(
                        _fd["theta"], _fd["is_left_eye"]
                    )
                    _dst_cs = int(
                        _fd.get("crop_size") or _fd["face_crop_tensor"].shape[-1]
                    )
                    _phi_tol = max(
                        3.5, 0.15 * float(_fd.get("fov_used_for_crop", 60.0))
                    )
                    _best_dist = float("inf")
                    _best_ckps = None
                    for _ct, _cp, _cleft, _src_cs, _ck5, _ckall in _kps_candidates:
                        if _cleft == _fd["is_left_eye"]:
                            continue
                        _td = _angular_diff_deg(_ct, _mir_theta)
                        _pd = abs(_cp - _fd["phi"])
                        if _td < 12.0 and _pd < _phi_tol:
                            _dist = _pd * 4.0 + _td
                            if _dist < _best_dist:
                                _best_dist = _dist
                                _best_ckps = (_src_cs, _ck5, _ckall)
                    if _best_ckps is not None:
                        _src_cs, _ck5, _ckall = _best_ckps
                        _scale = float(_dst_cs) / float(_src_cs) if _src_cs > 0 else 1.0
                        _k5_copy = np.asarray(_ck5, dtype=np.float32).copy()
                        if abs(_scale - 1.0) > 1e-6:
                            _k5_copy *= _scale
                        _fd["kps_on_crop"] = _k5_copy
                        if _ckall is not None:
                            _kall_copy = np.asarray(_ckall, dtype=np.float32).copy()
                            if abs(_scale - 1.0) > 1e-6:
                                _kall_copy *= _scale
                            _fd["kps_all_on_crop"] = _kall_copy
                        else:
                            _fd["kps_all_on_crop"] = None

        # Phase 2: recognition and target matching for all faces with valid landmarks.
        # Note: VR temporal KPS EMA runs AFTER recognition and stereo L/R pairing so
        # each matched target supplies a real identity_key (preventing track swaps
        # when two people cross in VR) and single-frame refreshes never spawn tracks.
        _min_face_pixels = getattr(self.worker, "_MIN_FACE_PIXELS", 20)
        _recognized_faces: list[dict[str, Any]] = []
        for _fd in _crop_landmark_results:
            if stop_event.is_set():
                break

            if _fd["kps_on_crop"] is None:
                # Improvement H: log faces that are detected but cannot be swapped
                # (landmark detection failed even after retry and stereo fallback).
                print(
                    f"[VR] Skipping face at theta={_fd['theta']:.1f}° phi={_fd['phi']:.1f}° "
                    f"({_fd['original_eye_side']}) — landmark detection failed."
                )
                del _fd["face_crop_tensor"]
                continue

            kps_on_crop = _fd["kps_on_crop"]
            if not is_detected_face_eligible_for_matching(
                kps_on_crop, _fd.get("bbox_eq"), _min_face_pixels
            ):
                del _fd["face_crop_tensor"]
                continue

            kps_all_on_crop = _fd["kps_all_on_crop"]
            face_crop_tensor = _fd["face_crop_tensor"]
            theta = _fd["theta"]
            phi = _fd["phi"]
            original_eye_side = _fd["original_eye_side"]
            dynamic_fov_for_crop = _fd["fov_used_for_crop"]
            similarity_type = "Auto"

            try:
                face_emb_crop, _ = self.worker.function_worker.run_recognize_direct(
                    face_crop_tensor,
                    kps_on_crop,
                    similarity_type,
                    control["RecognitionModelSelection"],
                )
            except faceutil.FaceAlignmentError as error:
                print(
                    f"[WARN] Frame {self.worker.frame_number}: skipping VR face: {error}"
                )
                del _fd["face_crop_tensor"]
                del face_crop_tensor
                continue

            try:
                best_target_button_vr, best_params_for_target_vr, match_score_vr = (
                    self.worker._find_best_target_match(
                        face_emb_crop,
                        control,
                        target_faces_snapshot,
                        default_params_snapshot=default_params_snapshot,
                    )
                )
            except TypeError:
                try:
                    best_target_button_vr, best_params_for_target_vr, match_score_vr = (
                        self.worker._find_best_target_match(
                            face_emb_crop, control, target_faces_snapshot
                        )
                    )
                except TypeError:
                    best_target_button_vr, best_params_for_target_vr, match_score_vr = (
                        self.worker._find_best_target_match(face_emb_crop, control)
                    )

            _recognized_faces.append(
                {
                    "bbox_eq": _fd.get("bbox_eq"),
                    "theta": theta,
                    "phi": phi,
                    "original_eye_side": original_eye_side,
                    "is_left_eye": _fd["is_left_eye"],
                    "face_crop_tensor": face_crop_tensor,
                    "crop_size": int(
                        _fd.get("crop_size") or face_crop_tensor.shape[-1]
                    ),
                    "kps_on_crop": kps_on_crop,
                    "kps_all_on_crop": kps_all_on_crop,
                    "target_button": best_target_button_vr,
                    "params": best_params_for_target_vr,
                    "match_score": float(match_score_vr)
                    if match_score_vr is not None
                    else -1.0,
                    "embedding": face_emb_crop,
                    "fov_used_for_crop": dynamic_fov_for_crop,
                    "neighbor_crop_bboxes": _fd.get("neighbor_crop_bboxes") or [],
                    "pair_id": None,
                }
            )

        # VR-Q4: Pair L/R crops by adaptive epipolar phi + horizontal partner_theta
        # (< 12.0° disparity, wrapping longitude mod 360° when applicable) with
        # embedding compatibility so marginal similarity differences never cause
        # one-eye-only swaps while never overwriting Person B with Person A's target.
        def _emb_cos_sim(e1: Any, e2: Any) -> float | None:
            if e1 is None or e2 is None:
                return None
            a = np.asarray(e1, dtype=np.float32).ravel()
            b = np.asarray(e2, dtype=np.float32).ravel()
            if a.size == 0 or a.size != b.size:
                return None
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denom <= 1e-12:
                return None
            return float(np.dot(a, b) / denom)

        _next_pair_id = 0
        if geometry.both_eyes and len(_recognized_faces) >= 2:
            _left_idxs = [
                i for i, f in enumerate(_recognized_faces) if f["is_left_eye"] is True
            ]
            _right_idxs = [
                i for i, f in enumerate(_recognized_faces) if f["is_left_eye"] is False
            ]
            _pair_candidates: list[tuple[float, int, int]] = []
            for _li in _left_idxs:
                _lf = _recognized_faces[_li]
                _expected_r_theta = geometry.partner_theta(_lf["theta"], True)
                for _ri in _right_idxs:
                    _rf = _recognized_faces[_ri]
                    _phi_diff = abs(_rf["phi"] - _lf["phi"])
                    _theta_diff = _angular_diff_deg(_rf["theta"], _expected_r_theta)
                    _phi_tol = max(
                        3.5,
                        0.15
                        * max(
                            float(_lf["fov_used_for_crop"]),
                            float(_rf["fov_used_for_crop"]),
                        ),
                    )
                    if _phi_diff < _phi_tol and _theta_diff < 12.0:
                        _cos = _emb_cos_sim(_lf.get("embedding"), _rf.get("embedding"))
                        if _cos is not None and _cos < 0.4:
                            continue
                        _pair_candidates.append(
                            (_phi_diff * 4.0 + _theta_diff, _li, _ri)
                        )
            _pair_candidates.sort(key=lambda t: t[0])
            _used_l: set[int] = set()
            _used_r: set[int] = set()
            for _, _li, _ri in _pair_candidates:
                if _li in _used_l or _ri in _used_r:
                    continue
                _lf = _recognized_faces[_li]
                _rf = _recognized_faces[_ri]
                _l_tgt = _lf["target_button"]
                _r_tgt = _rf["target_button"]
                # Never overwrite a distinct matched person in the other eye
                if _l_tgt is not None and _r_tgt is not None:
                    _l_id = getattr(_l_tgt, "face_id", id(_l_tgt))
                    _r_id = getattr(_r_tgt, "face_id", id(_r_tgt))
                    if _l_id != _r_id:
                        continue
                _used_l.add(_li)
                _used_r.add(_ri)
                _lf["pair_id"] = _next_pair_id
                _rf["pair_id"] = _next_pair_id
                _next_pair_id += 1

                # Share the stronger target match across both eyes of the stereo pair
                if _l_tgt is not None and _r_tgt is None:
                    _rf["target_button"] = _l_tgt
                    _rf["params"] = _lf["params"]
                    _rf["match_score"] = _lf["match_score"]
                elif _r_tgt is not None and _l_tgt is None:
                    _lf["target_button"] = _r_tgt
                    _lf["params"] = _rf["params"]
                    _lf["match_score"] = _rf["match_score"]
                elif _l_tgt is not None and _r_tgt is not None:
                    if _lf["match_score"] >= _rf["match_score"]:
                        _rf["target_button"] = _l_tgt
                        _rf["params"] = _lf["params"]
                        _rf["match_score"] = _lf["match_score"]
                    else:
                        _lf["target_button"] = _r_tgt
                        _lf["params"] = _rf["params"]
                        _lf["match_score"] = _rf["match_score"]

        for _rf_item in _recognized_faces:
            if _rf_item["pair_id"] is None:
                _rf_item["pair_id"] = _next_pair_id
                _next_pair_id += 1

        # VR-C3: Only matched targets enter analyzed_faces_for_vr (never unmatched
        # bystanders when ForceSwapToggle is True; ForceSwapToggle is checked inside
        # _process_single_vr_perspective_crop_multi for matched targets without inputs).
        for _rf_item in _recognized_faces:
            best_target_button_vr = _rf_item["target_button"]
            if best_target_button_vr:
                ensure_target_face_kv_map(self.worker, best_target_button_vr, control)
                analyzed_faces_for_vr.append(_rf_item)
            else:
                if compare_mode_vr_early:
                    unmatched_compare_crops.append(_rf_item["face_crop_tensor"])
                else:
                    del _rf_item["face_crop_tensor"]

        # VR-F3d: Enforce SwapOnlyBestMatchEnableToggle in VR (keep single best-matching
        # stereo pair per target face in Both-Eyes mode, or single best match in Single-Eye).
        if (
            control.get("SwapOnlyBestMatchEnableToggle", False)
            and analyzed_faces_for_vr
        ):
            _best_pair_per_target: dict[Any, tuple[float, int]] = {}
            for _item in analyzed_faces_for_vr:
                _tid = getattr(
                    _item["target_button"], "face_id", id(_item["target_button"])
                )
                _pid = _item["pair_id"]
                _score = _item["match_score"]
                if (
                    _tid not in _best_pair_per_target
                    or _score > _best_pair_per_target[_tid][0]
                ):
                    _best_pair_per_target[_tid] = (_score, _pid)
            _kept_faces: list[dict[str, Any]] = []
            for _item in analyzed_faces_for_vr:
                _tid = getattr(
                    _item["target_button"], "face_id", id(_item["target_button"])
                )
                if _item["pair_id"] == _best_pair_per_target[_tid][1]:
                    _kept_faces.append(_item)
                else:
                    if compare_mode_vr_early:
                        unmatched_compare_crops.append(_item["face_crop_tensor"])
                    else:
                        del _item["face_crop_tensor"]
            analyzed_faces_for_vr = _kept_faces

        # Identity-aware VR temporal KPS EMA smoothing (after recognition & stereo
        # L/R pairing so both eyes receive the resolved target identity_key, unmatched
        # bystanders are skipped, and paused single-frame refreshes never mutate EMA).
        if (
            control.get("KPSSmoothingEnableToggle", False)
            and not getattr(self.worker, "is_single_frame", False)
            and analyzed_faces_for_vr
        ):
            _seq_det = getattr(
                getattr(self.worker, "video_processor", None),
                "sequential_detector",
                None,
            )
            _smooth_fn = getattr(_seq_det, "smooth_vr_crop_landmarks", None)
            if callable(_smooth_fn):
                _kps_alpha = max(
                    0.01,
                    min(1.0, float(control.get("KPSEmaAlphaSlider", 35)) / 100.0),
                )
                _raw_fn = getattr(self.worker, "frame_number", -1)
                _frame_arg = (
                    int(_raw_fn)
                    if isinstance(_raw_fn, (int, np.integer)) and int(_raw_fn) >= 0
                    else None
                )
                for _item in analyzed_faces_for_vr:
                    if _item.get("kps_on_crop") is None:
                        continue
                    try:
                        _eye_key = _item["original_eye_side"]
                        _crop_sz = int(
                            _item.get("crop_size")
                            or _item["face_crop_tensor"].shape[-1]
                        )
                        _rot_theta = geometry.rotation_theta(
                            _item["theta"], _item["is_left_eye"]
                        )
                        _tgt_btn = _item.get("target_button")
                        _id_key = (
                            str(getattr(_tgt_btn, "face_id", ""))
                            if _tgt_btn is not None
                            else ""
                        ) or None
                        _smoothed_5 = _smooth_fn(
                            _eye_key,
                            _item["theta"],
                            _item["phi"],
                            _item["kps_on_crop"],
                            _kps_alpha,
                            frame_number=_frame_arg,
                            fov=_item["fov_used_for_crop"],
                            crop_size=_crop_sz,
                            rot_theta=_rot_theta,
                            identity_key=_id_key,
                        )
                        if isinstance(_smoothed_5, np.ndarray):
                            _item["kps_on_crop"] = _smoothed_5
                        _kps_all = _item.get("kps_all_on_crop")
                        if isinstance(_kps_all, np.ndarray) and _kps_all.size > 0:
                            if _kps_all.shape == _item["kps_on_crop"].shape:
                                _item["kps_all_on_crop"] = _item["kps_on_crop"]
                            else:
                                _smoothed_all = _smooth_fn(
                                    _eye_key,
                                    _item["theta"],
                                    _item["phi"],
                                    _kps_all,
                                    _kps_alpha,
                                    frame_number=_frame_arg,
                                    fov=_item["fov_used_for_crop"],
                                    crop_size=_crop_sz,
                                    rot_theta=_rot_theta,
                                    identity_key=_id_key,
                                )
                                if isinstance(_smoothed_all, np.ndarray):
                                    _item["kps_all_on_crop"] = _smoothed_all
                    except Exception as _ema_err:
                        print(f"[WARN] VR KPS EMA smoothing failed: {_ema_err}")

        # Process collected faces (grouped by stereo pair_id for VR-Q4 consistency)
        compare_mode_active_vr = (
            self.worker.is_view_face_mask or self.worker.is_view_face_compare
        )
        vr_compare_crops: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
        ] = []
        # Include unmatched detected faces in compare view (original shown on both sides, no mask)
        for _unmatched in unmatched_compare_crops:
            vr_compare_crops.append((_unmatched, _unmatched, None))

        _yawnet_enabled = bool(
            control.get("LandmarkDetectToggle", True)
            and control.get("YawNetEnableToggle", False)
        )
        _yawnet_min_kappa = float(
            control.get("YawNetMinKappaDecimalSlider", 0.0) or 0.0
        )

        # Group analyzed faces by pair_id while preserving order
        _pair_groups: dict[int, list[dict[str, Any]]] = {}
        for _item in analyzed_faces_for_vr:
            _pair_groups.setdefault(_item["pair_id"], []).append(_item)

        for _group_items in _pair_groups.values():
            # VR-Q4: For a stereo pair with AutoMouth enabled, evaluate mouth score
            # on both eyes, take the higher score, and tick _apply_auto_mouth ONCE
            # so both eyes get identical mouth-restorer params and 1 EMA tick/frame.
            _shared_pair_params: dict[str, Any] | None = None
            if len(_group_items) == 2 and _group_items[0]["params"].get(
                "AutoMouthExpressionEnableToggle", False
            ):
                _pair_target = _group_items[0]["target_button"]
                _pair_params = _group_items[0]["params"]
                _pair_is_dfm = _pair_params.get(
                    "SwapModelSelection"
                ) == "DeepFaceLive (DFM)" and bool(
                    _pair_params.get("DFMModelSelection")
                )
                _pair_has_input = bool(
                    swap_button_is_checked_global
                    and (
                        _pair_is_dfm
                        or (
                            _pair_target is not None
                            and (
                                bool(
                                    getattr(_pair_target, "assigned_input_faces", None)
                                )
                                or bool(
                                    getattr(
                                        _pair_target, "assigned_merged_embeddings", None
                                    )
                                )
                                or bool(
                                    getattr(
                                        _pair_target, "assigned_input_embedding", None
                                    )
                                )
                            )
                        )
                    )
                )
                _pipeline = getattr(self.worker, "pipeline_processor", None)
                _detect_mouth_fn = getattr(
                    _pipeline, "_detect_mouth_action_score", None
                )
                if callable(_detect_mouth_fn):
                    _scores = []
                    for _gi in _group_items:
                        _sc = _detect_mouth_fn(vr_crop_chw=_gi["face_crop_tensor"])
                        if _sc is not None:
                            _scores.append(float(_sc))
                    _pair_ratio = max(_scores) if _scores else None
                    try:
                        _shared_pair_params = self.worker._apply_auto_mouth(
                            cast(dict, _group_items[0]["params"]),
                            _group_items[0]["target_button"],
                            precomputed_ratio=_pair_ratio,
                            use_precomputed_ratio=True,
                            enable_iris=_pair_has_input,
                        )
                    except TypeError:
                        _shared_pair_params = self.worker._apply_auto_mouth(
                            cast(dict, _group_items[0]["params"]),
                            _group_items[0]["target_button"],
                            vr_crop_chw=_group_items[0]["face_crop_tensor"],
                            enable_iris=_pair_has_input,
                        )
                else:
                    _shared_pair_params = self.worker._apply_auto_mouth(
                        cast(dict, _group_items[0]["params"]),
                        _group_items[0]["target_button"],
                        vr_crop_chw=_group_items[0]["face_crop_tensor"],
                        enable_iris=_pair_has_input,
                    )

            for _eye_idx, item_data in enumerate(_group_items):
                original_crop_for_compare = (
                    item_data["face_crop_tensor"].clone()
                    if compare_mode_active_vr
                    else None
                )

                # VR-F3c: run YawNet on perspective crop when enabled
                _crop_yawnet_deg: float | None = None
                _crop_bbox_for_yaw: np.ndarray | None = None
                if _yawnet_enabled:
                    _ch, _cw = (
                        int(item_data["face_crop_tensor"].shape[1]),
                        int(item_data["face_crop_tensor"].shape[2]),
                    )
                    _k5 = item_data["kps_on_crop"]
                    if _k5 is not None and len(_k5) > 0:
                        _kmin = np.min(_k5, axis=0)
                        _kmax = np.max(_k5, axis=0)
                        _span = max(
                            float(_kmax[0] - _kmin[0]),
                            float(_kmax[1] - _kmin[1]),
                            _cw * 0.25,
                        )
                        _cx_k = float((_kmin[0] + _kmax[0]) * 0.5)
                        _cy_k = float((_kmin[1] + _kmax[1]) * 0.5)
                        _crop_bbox_for_yaw = np.array(
                            [
                                max(0.0, _cx_k - _span),
                                max(0.0, _cy_k - _span),
                                min(float(_cw - 1), _cx_k + _span),
                                min(float(_ch - 1), _cy_k + _span),
                            ],
                            dtype=np.float32,
                        )
                    else:
                        _ypad = int(_cw * 0.025)
                        _crop_bbox_for_yaw = np.array(
                            [_ypad, _ypad, _cw - _ypad, _ch - _ypad], dtype=np.float32
                        )
                    _head_bboxes_crop = (
                        self.worker.function_worker.run_detect_head_bboxes(
                            item_data["face_crop_tensor"]
                        )
                    )
                    _yaw_res = self.worker.function_worker.estimate_head_yaw(
                        item_data["face_crop_tensor"],
                        _crop_bbox_for_yaw,
                        head_bboxes=_head_bboxes_crop,
                        min_kappa=_yawnet_min_kappa,
                    )
                    if _yaw_res is not None:
                        _crop_yawnet_deg = _yaw_res[0]

                _persp_alpha_mask: torch.Tensor | None = None
                self._last_vr_crop_kps_203 = None
                if swap_button_is_checked_global or edit_button_is_checked_global:
                    vr_neighbor_kps5: list[np.ndarray] = []
                    for _nb_box in item_data.get("neighbor_crop_bboxes") or []:
                        _nb_k5 = self._estimate_neighbor_kps5_from_bbox(_nb_box)
                        if _nb_k5 is not None:
                            vr_neighbor_kps5.append(_nb_k5)
                    vr_crop_extra_kwargs: dict[str, Any] = {
                        "vr_track_geo": (
                            float(item_data["theta"]),
                            float(item_data["phi"]),
                            float(item_data["fov_used_for_crop"]),
                            float(
                                geometry.rotation_theta(
                                    item_data["theta"], item_data["is_left_eye"]
                                )
                            ),
                        )
                    }
                    if vr_neighbor_kps5:
                        vr_crop_extra_kwargs["neighbor_faces_kps5"] = vr_neighbor_kps5
                    (
                        processed_crop_for_stitching,
                        vr_crop_swap_mask,
                        _persp_alpha_mask,
                    ) = self._process_single_vr_perspective_crop_multi(
                        item_data["face_crop_tensor"],
                        item_data["target_button"],
                        item_data["params"],
                        control,
                        kps_5_on_crop_param=item_data["kps_on_crop"],
                        kps_all_on_crop_param=item_data["kps_all_on_crop"],
                        swap_button_is_checked_global=swap_button_is_checked_global,
                        edit_button_is_checked_global=edit_button_is_checked_global,
                        eye_side_for_debug=item_data["original_eye_side"],
                        kv_map_for_swap=(
                            getattr(item_data["target_button"], "aged_kv_map", None)
                            if item_data["params"].get("FaceReagingEnableToggle", False)
                            and getattr(item_data["target_button"], "aged_kv_map", None)
                            is not None
                            else getattr(
                                item_data["target_button"], "assigned_kv_map", None
                            )
                        ),
                        yawnet_deg=_crop_yawnet_deg,
                        precomputed_params_for_swap=_shared_pair_params,
                        reuse_color_stats_ema=(len(_group_items) == 2 and _eye_idx > 0),
                        **vr_crop_extra_kwargs,
                    )
                else:
                    processed_crop_for_stitching = item_data["face_crop_tensor"]
                    vr_crop_swap_mask = None

                # VR-F3b: Face Detailer post-pass on blended perspective crop
                if (
                    control.get("FaceDetailerEnableToggle", False)
                    and not self.worker.is_view_face_mask
                    and not self.worker.is_view_face_compare
                ):
                    try:
                        _fd_runner = getattr(
                            self.worker.models_processor, "face_detailer", None
                        )
                        if _fd_runner is not None and callable(
                            getattr(_fd_runner, "apply", None)
                        ):
                            _detailed = _fd_runner.apply(
                                processed_crop_for_stitching, control
                            )
                            if (
                                isinstance(_detailed, torch.Tensor)
                                and _detailed is not processed_crop_for_stitching
                            ):
                                processed_crop_for_stitching = _detailed
                                _persp_alpha_mask = None
                        elif hasattr(
                            self.worker.function_worker, "apply_face_detailer"
                        ):
                            _detailed = self.worker.function_worker.apply_face_detailer(
                                processed_crop_for_stitching, control
                            )
                            if (
                                isinstance(_detailed, torch.Tensor)
                                and _detailed is not processed_crop_for_stitching
                            ):
                                processed_crop_for_stitching = _detailed
                                _persp_alpha_mask = None
                    except Exception as e_fd:
                        print(f"[ERROR] VR Face detailer pass failed: {e_fd}")

                # VR-F3e: draw landmarks on perspective crop when ShowLandmarksEnableToggle is on
                # Match Standard 2D mode (_resolve_landmarks_to_draw): only enter manual 5-pt
                # adjustment mode on LandmarksPositionAdjEnableToggle; otherwise cascade
                # dense kps_all -> 203-pt kps_203 -> base 5-pt kps_5.
                _drew_crop_overlay = False
                _k_203 = self._last_vr_crop_kps_203
                self._last_vr_crop_kps_203 = None
                if control.get("ShowLandmarksEnableToggle", False):
                    _use_adj = bool(
                        item_data["params"].get(
                            "LandmarksPositionAdjEnableToggle", False
                        )
                    )
                    _k_all = item_data.get("kps_all_on_crop")
                    _k_5 = item_data.get("kps_on_crop")
                    if _use_adj:
                        _overlay_src_kps = None
                        _tgt_btn_ov = item_data.get("target_button")
                        if _tgt_btn_ov is not None and item_data["params"].get(
                            "FaceKeypointsReplaceEnableToggle", False
                        ):
                            _in_faces_ov = getattr(
                                _tgt_btn_ov, "assigned_input_faces", None
                            )
                            if _in_faces_ov:
                                _first_store_ov = next(
                                    iter(_in_faces_ov.values()), None
                                )
                                if isinstance(_first_store_ov, dict):
                                    _overlay_src_kps = _first_store_ov.get("kps_5")
                            elif getattr(
                                _tgt_btn_ov, "assigned_merged_embeddings", None
                            ):
                                _first_store_ov = next(
                                    iter(
                                        _tgt_btn_ov.assigned_merged_embeddings.values()
                                    ),
                                    None,
                                )
                                if isinstance(_first_store_ov, dict):
                                    _overlay_src_kps = _first_store_ov.get("kps_5")
                        _lm_pts = (
                            keypoints_adjustments(
                                _k_5,
                                cast(dict, item_data["params"]),
                                source_kps=_overlay_src_kps,
                            )
                            if _k_5 is not None
                            else None
                        )
                        _lm_color = (255, 0, 0)
                    elif _k_all is not None and len(_k_all) > 5:
                        _lm_pts, _lm_color = _k_all, (0, 255, 255)
                    elif _k_203 is not None and len(_k_203) == 203:
                        _lm_pts, _lm_color = _k_203, (0, 165, 255)
                    else:
                        _lm_pts, _lm_color = _k_5, (0, 255, 0)
                    if _lm_pts is not None:
                        _tmp_hwc = processed_crop_for_stitching.permute(1, 2, 0)
                        _tmp_hwc = paint_landmarks_on_image(
                            _tmp_hwc, [{"kps": _lm_pts, "color": _lm_color}]
                        )
                        processed_crop_for_stitching = _tmp_hwc.permute(2, 0, 1)
                        _drew_crop_overlay = True

                # VR-F3c: draw YawNet orientation ring on perspective crop when enabled
                if (
                    control.get("ShowYawNetRingToggle", False)
                    and _yawnet_enabled
                    and _crop_yawnet_deg is not None
                    and _crop_bbox_for_yaw is not None
                ):
                    processed_crop_for_stitching = draw_head_yaw_ring_on_faces(
                        processed_crop_for_stitching,
                        [{"bbox": _crop_bbox_for_yaw, "yawnet_deg": _crop_yawnet_deg}],
                    )
                    _drew_crop_overlay = True

                if compare_mode_active_vr and original_crop_for_compare is not None:
                    vr_compare_crops.append(
                        (
                            original_crop_for_compare,
                            processed_crop_for_stitching,
                            vr_crop_swap_mask,
                        )
                    )

                # Skip P2E stitching when swap_core failed/no-op'd and no overlay was drawn
                _crop_was_modified = (
                    processed_crop_for_stitching is not item_data["face_crop_tensor"]
                    or _persp_alpha_mask is not None
                    or _drew_crop_overlay
                )
                if _crop_was_modified:
                    # VR-07 / VR-Q1: append (is_left_eye, tensor, theta, phi, fov, persp_mask)
                    processed_perspective_crops_details.append(
                        (
                            item_data["is_left_eye"],
                            processed_crop_for_stitching,
                            item_data["theta"],
                            item_data["phi"],
                            item_data["fov_used_for_crop"],
                            None if _drew_crop_overlay else _persp_alpha_mask,
                        )
                    )
                del item_data["face_crop_tensor"]

        # N-M18: In Compare / Mask diagnostic view, return the compare grid directly
        # BEFORE cloning the 8K equirectangular frame and running P2E stitching.
        if compare_mode_active_vr and vr_compare_crops:
            _compare_early = self._build_vr_compare_image(vr_compare_crops)
            if _compare_early is not None:
                return _compare_early

        # Stitch back
        # FW-PERF-12: skip PerspectiveConverter instantiation when there are no crops to stitch
        if not processed_perspective_crops_details:
            # VR-F3f: still render unmatched_compare_crops in Compare/Mask view when 0 faces matched
            if compare_mode_active_vr and vr_compare_crops:
                _compare_early = self._build_vr_compare_image(vr_compare_crops)
                if _compare_early is not None:
                    return _compare_early
            _result_no_stitch = original_equirect_tensor_for_vr
            _det_faces_eq = self._build_vr_bbox_overlay_entries(
                bboxes_eq_np, _recognized_faces, target_faces_snapshot
            )
            if control.get("ShowAllDetectedFacesBBoxToggle", False) and _det_faces_eq:
                _result_no_stitch = draw_bounding_boxes_on_detected_faces(
                    _result_no_stitch, _det_faces_eq
                )
            if control.get("ShowByteTrackBBoxToggle", False) and _det_faces_eq:
                _result_no_stitch = draw_bounding_boxes_on_detected_faces(
                    _result_no_stitch, _det_faces_eq, color_rgb=[255, 165, 0]
                )
            return _result_no_stitch

        final_equirect_torch_cxhxw_rgb_uint8 = original_equirect_tensor_for_vr.clone()

        # Improvement K: cache PerspectiveConverter across frames (like E2P converter).
        # PerspectiveConverter only uses img_numpy_rgb_uint8 for its dimensions; the
        # per-frame image content is not stored in the converter itself (stitch_single_perspective
        # receives the target tensor directly).  We can therefore reuse the cached instance
        # whenever the geometry is unchanged, avoiding repeated kernel allocation.
        # NOTE: deliberately uses _vr_p2e_geometry (NOT _vr_geometry) for this check.
        # _vr_geometry is updated by the E2P branch above, so by the time we reach this
        # point it always equals geometry.  A separate tracking attribute ensures the
        # P2E converter is properly recreated when the geometry changes.
        if self._vr_p2e_converter is None or self._vr_p2e_geometry != geometry:
            self._vr_p2e_converter = PerspectiveConverter(
                original_equirect_tensor_for_vr,
                device=self.worker.models_processor.device,
                geometry=geometry,
            )
            self._vr_p2e_geometry = geometry
        p2e_converter = self._vr_p2e_converter

        # VR-15: check stop_event in stitching loop so we can abort early
        # VR-07 / VR-Q1: pass exact face persp_alpha_mask to stitch_single_perspective
        for (
            _is_left_eye,
            _crop_tensor,
            _theta,
            _phi,
            _fov,
            _persp_mask,
        ) in processed_perspective_crops_details:
            if stop_event is not None and stop_event.is_set():
                break
            _stitch_kwargs: dict[str, Any] = {
                "target_equirect_torch_cxhxw_rgb_uint8": final_equirect_torch_cxhxw_rgb_uint8,
                "processed_crop_torch_cxhxw_rgb_uint8": _crop_tensor,
                "theta": _theta,
                "phi": _phi,
                "fov": _fov,
                "is_left_eye": _is_left_eye,
            }
            if _persp_mask is not None:
                try:
                    p2e_converter.stitch_single_perspective(
                        **_stitch_kwargs,
                        persp_alpha_mask=_persp_mask,
                    )
                except TypeError:
                    p2e_converter.stitch_single_perspective(**_stitch_kwargs)
            else:
                p2e_converter.stitch_single_perspective(**_stitch_kwargs)
            # FW-MEM-02: release the crop tensor immediately after stitching
            del _crop_tensor

        processed_tensor_rgb_uint8 = final_equirect_torch_cxhxw_rgb_uint8

        # --- Bounding box overlays on the stitched equirectangular image ---
        _det_faces_eq = self._build_vr_bbox_overlay_entries(
            bboxes_eq_np, _recognized_faces, target_faces_snapshot
        )
        if control.get("ShowAllDetectedFacesBBoxToggle", False) and _det_faces_eq:
            processed_tensor_rgb_uint8 = draw_bounding_boxes_on_detected_faces(
                processed_tensor_rgb_uint8, _det_faces_eq
            )
        if control.get("ShowByteTrackBBoxToggle", False) and _det_faces_eq:
            processed_tensor_rgb_uint8 = draw_bounding_boxes_on_detected_faces(
                processed_tensor_rgb_uint8, _det_faces_eq, color_rgb=[255, 165, 0]
            )

        # Cleanup
        # VR-08: equirect_converter is now self._vr_converter (cached); do not del it
        # Improvement K: p2e_converter is now self._vr_p2e_converter (cached); do not del it
        del processed_perspective_crops_details, analyzed_faces_for_vr
        # FW-MEM-1: removed torch.cuda.empty_cache() — calling it per-frame
        # defeats the CUDA caching allocator and causes unnecessary overhead.

        # VR-MEM-03: periodic CUDA allocator flush to prevent VRAM fragmentation
        # over long recording sessions. Per-worker counter
        # staggers flushes across 8 pool workers so they don't all flush simultaneously.
        # empty_cache() returns fragmented free blocks to CUDA; gc.collect() clears
        # Python cyclic garbage that may hold tensor references.
        # Release per-frame 8K tensor references held by the zero-copy E2P converter
        # so periodic GC / idle workers never pin ~100-400 MB VRAM between frames.
        if isinstance(EquirectangularConverter, type) and isinstance(
            self._vr_converter, EquirectangularConverter
        ):
            self._vr_converter.equirect_tensor_cxhxw_rgb_uint8 = None  # type: ignore[assignment]
            if self._vr_converter.e2p_instance is not None:
                self._vr_converter.e2p_instance._img_tensor_cxhxw_rgb_uint8 = None  # type: ignore[assignment]
                self._vr_converter.e2p_instance._img_float = None

        self._vr_processed_count += 1
        if self._vr_processed_count % 300 == 0:
            fw = getattr(self.worker, "function_worker", None)
            if fw is not None and hasattr(fw, "safe_empty_cuda_cache"):
                try:
                    fw.safe_empty_cuda_cache(run_gc=True)
                except Exception:
                    pass
            else:
                gc.collect()
                platform_support.empty_cache()

        # --- VR Compare/Mask view ---
        # Build side-by-side crop strips when Face Compare or Face Mask is active.
        if compare_mode_active_vr and vr_compare_crops:
            _compare_img = self._build_vr_compare_image(vr_compare_crops)
            if _compare_img is not None:
                return _compare_img

        return processed_tensor_rgb_uint8

    @staticmethod
    def _build_vr_bbox_overlay_entries(
        bboxes_eq_np: Any,
        recognized_faces: list[dict[str, Any]],
        target_faces_snapshot: dict[Any, Any] | None,
    ) -> list[dict[str, Any]]:
        """Build bbox overlay entries with friendly target names or Unknown 1/2 labels."""
        if bboxes_eq_np is None or len(bboxes_eq_np) == 0:
            return []

        target_display_names = build_target_face_display_names(target_faces_snapshot)
        entries: list[dict[str, Any]] = []
        unmatched_entries: list[tuple[float, int, dict[str, Any]]] = []

        for idx, row in enumerate(bboxes_eq_np):
            bbox_coords = row[:4]
            entry: dict[str, Any] = {"bbox": bbox_coords, "matched_target": None}

            matched_rec = None
            for rec in recognized_faces:
                rec_bbox = rec.get("bbox_eq")
                if rec_bbox is None or len(rec_bbox) < 4:
                    continue
                if np.allclose(
                    np.asarray(bbox_coords, dtype=np.float32),
                    np.asarray(rec_bbox[:4], dtype=np.float32),
                    atol=2.0,
                ):
                    matched_rec = rec
                    break

            if matched_rec is not None and matched_rec.get("target_button") is not None:
                tgt = matched_rec["target_button"]
                tgt_fid = str(getattr(tgt, "face_id", ""))
                fallback_name = (
                    str(getattr(tgt, "display_name", "") or "").strip() or "Face"
                )
                entry["matched_target"] = tgt
                entry["display_name"] = target_display_names.get(tgt_fid, fallback_name)
                rec_score = matched_rec.get("match_score")
                if rec_score is not None and float(rec_score) >= 0.0:
                    entry["match_score"] = float(rec_score)
            else:
                unmatched_entries.append((float(bbox_coords[0]), idx, entry))

            entries.append(entry)

        unmatched_entries.sort(key=lambda item: (item[0], item[1]))
        for unknown_idx, (_, _, entry) in enumerate(unmatched_entries, start=1):
            entry["display_name"] = f"Unknown {unknown_idx}"

        return entries
