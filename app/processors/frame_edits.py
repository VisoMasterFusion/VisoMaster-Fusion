from collections import OrderedDict
import threading
from typing import TYPE_CHECKING, Any

import torch
import numpy as np
from torchvision.transforms import v2
import kornia.geometry.transform as kgm

from app.processors.utils import faceutil

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker


class FrameEdits:
    """
    Manages Face Editing operations (Expression restoration, LivePortrait editing, Makeup).
    Moves high-level processing logic out of FrameWorker.

    This class handles the 'LivePortrait' pipeline, including:
    - Motion Extraction (Pose, Expression)
    - Temporal Smoothing (SmartSmoother & OneEuroFilter)
    - Feature Retargeting (Eyes, Lips)
    - Image Warping and Pasting
    """

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ):
        """
        Initializes the FrameEdits class.

        Args:
            models_processor: Reference to the central model manager (provides models & device).
            function_worker: The central FunctionWorker instance. Passed to sub-processors
                              so they can route calls through this Facade.
        """
        self.models_processor = models_processor
        self.function_worker = function_worker

        # Transforms will be updated per frame/settings via set_transforms
        self._transforms_lock = threading.Lock()
        self.t256_face: v2.Resize = v2.Resize(
            (256, 256),
            interpolation=v2.InterpolationMode.BILINEAR,
        )
        self.interpolation_expression_faceeditor_back = None

        # Persistent VRAM caches for Recast masks (thread-safe, device-keyed & bounded)
        self._recast_cache_lock = threading.Lock()
        self._recast_feather_masks: OrderedDict[tuple[int, str], torch.Tensor] = (
            OrderedDict()
        )
        self._recast_feather_masks_max_size = 16
        self._recast_base_warp_masks: dict[str, torch.Tensor] = {}

        # Thread-safe caches for lip array and Face Shaping GPU grids (keyed by device)
        self._lp_lip_cache_lock = threading.Lock()
        self._cached_lp_lip_tensor: dict[str, torch.Tensor] = {}
        self._shaping_cache_lock = threading.Lock()
        self._shaping_cache: OrderedDict[tuple[int, int, str], dict[str, Any]] = (
            OrderedDict()
        )
        self._shaping_cache_max_size = 8

    def unload_models(self) -> None:
        """Clears device-bound GPU caches held by FrameEdits (safe across provider switches)."""
        recast_lock = getattr(self, "_recast_cache_lock", None)
        if recast_lock is not None:
            with recast_lock:
                if hasattr(self, "_recast_feather_masks"):
                    self._recast_feather_masks.clear()
                if hasattr(self, "_recast_base_warp_masks"):
                    self._recast_base_warp_masks.clear()
                if hasattr(self, "_recast_base_warp_mask"):
                    self._recast_base_warp_mask = None
        else:
            if hasattr(self, "_recast_feather_masks"):
                self._recast_feather_masks.clear()
            if hasattr(self, "_recast_base_warp_masks"):
                self._recast_base_warp_masks.clear()
            if hasattr(self, "_recast_base_warp_mask"):
                self._recast_base_warp_mask = None

        shaping_lock = getattr(self, "_shaping_cache_lock", None)
        if shaping_lock is not None:
            with shaping_lock:
                self._shaping_cache.clear()
        elif hasattr(self, "_shaping_cache"):
            self._shaping_cache.clear()

        lip_lock = getattr(self, "_lp_lip_cache_lock", None)
        if lip_lock is not None:
            with lip_lock:
                self._cached_lp_lip_tensor.clear()
        elif hasattr(self, "_cached_lp_lip_tensor"):
            self._cached_lp_lip_tensor.clear()

    def set_transforms(self, t256_face, interpolation_expression_faceeditor_back):
        """
        Updates the scaling transforms and interpolation modes based on current control settings.
        Called from FrameWorker.set_scaling_transforms.

        Always sets self.t256_face so callers never fall back to a lazy init that
        ignores the requested interpolation mode.
        """
        lock = getattr(self, "_transforms_lock", None)
        if lock is not None:
            with lock:
                if t256_face is not None:
                    self.t256_face = t256_face
                else:
                    self.t256_face = v2.Resize(
                        (256, 256),
                        interpolation=v2.InterpolationMode.BILINEAR,
                        antialias=False,
                    )
                self.interpolation_expression_faceeditor_back = (
                    interpolation_expression_faceeditor_back
                )
        else:
            if t256_face is not None:
                self.t256_face = t256_face
            else:
                self.t256_face = v2.Resize(
                    (256, 256),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )
            self.interpolation_expression_faceeditor_back = (
                interpolation_expression_faceeditor_back
            )

    def _get_transforms(self):
        """Atomically snapshot (t256_face, interpolation_mode) under _transforms_lock (N-M27)."""
        lock = getattr(self, "_transforms_lock", None)
        if lock is not None:
            with lock:
                t256_face = self.t256_face
                interp = self.interpolation_expression_faceeditor_back
        else:
            t256_face = self.t256_face
            interp = self.interpolation_expression_faceeditor_back
        interp_mode = interp if interp is not None else v2.InterpolationMode.BILINEAR
        return t256_face, interp_mode

    def _apply_kornia_warp(
        self, out: torch.Tensor, M_c2o: np.ndarray, dsize: tuple[int, int]
    ) -> torch.Tensor:
        """
        Internal helper to warp and paste the processed face back into the original frame using Kornia.
        Optimized to reduce code duplication and improve PCIe transfer latency.

        Args:
            out: The processed face tensor (C, H, W).
            M_c2o: Transformation matrix (Crop to Original).
            dsize: Destination size (Height, Width) of the full frame.

        Returns:
            torch.Tensor: The warped tensor ready for blending.
        """
        out = faceutil.pad_image_by_size(out, dsize)

        # OPTIMIZED: non_blocking=True prevents the CPU thread from stalling while waiting
        # for the RAM-to-VRAM transfer to complete via the PCIe bus.
        M_c2o_tensor = (
            torch.from_numpy(M_c2o)
            .float()
            .unsqueeze(0)
            .to(out.device, non_blocking=True)
        )

        out_b = out.unsqueeze(0) if out.dim() == 3 else out
        out = kgm.warp_affine(
            out_b,
            M_c2o_tensor,
            dsize=(dsize[0], dsize[1]),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)

        return out

    @torch.no_grad()
    def apply_face_expression_restorer(
        self,
        driving: torch.Tensor,
        target: torch.Tensor,
        parameters: dict,
        control: dict,
        driving_kps: np.ndarray | None = None,
        target_kps: np.ndarray | None = None,
    ) -> torch.Tensor:
        """
        Restores the expression of the face using the LivePortrait model pipeline.

        Features:
        - Target Smoothing to reduce global jitter.
        - Ratio Smoothing (Eyes/Lips) to reduce high-frequency jitter on cilia/mouth.
        - Smart Dynamic Boost for Micro-Expressions: Amplifies subtle motions while
          protecting strong expressions from distortion.

        Args:
            driving: The original face tensor (source of expression).
            target: The swapped face tensor (destination of expression).
            parameters: Dictionary containing UI parameters.

        Returns:
            torch.Tensor: The expression-restored face image.
        """
        # SETUP THE ASYNCHRONOUS CONTEXT
        import contextlib

        # VRAM Leak: Creating a new cuda.Stream() per frame fragments the Caching Allocator
        # and explodes VRAM. We use the current stream (inherited from FrameWorker) instead.
        mp = getattr(self, "models_processor", None)
        local_stream = (
            torch.cuda.current_stream(getattr(mp, "gpu_id", 0))
            if getattr(mp, "device_type", "cuda") == "cuda"
            and torch.cuda.is_available()
            else None
        )
        stream_context = (
            torch.cuda.stream(local_stream)
            if local_stream
            else contextlib.nullcontext()
        )

        with stream_context, torch.no_grad():
            # --- CONFIGURATION ---
            use_mean_eyes = control.get("LandmarkMeanEyesToggle", False)
            # Sanitized Mode Selection
            mode_raw = parameters.get("FaceExpressionModeSelection", "Advanced")
            mode = mode_raw.strip() if isinstance(mode_raw, str) else "Advanced"

            # PARAMETER: Micro-Expression Strength
            # 1.0 = Realistic Transfer. < 1.0 = Dampened. > 1.0 = Boosted.
            micro_expression_boost = parameters.get(
                "FaceExpressionMicroExpressionBoostDecimalSlider", 0.50
            )

            # --- DRIVING FACE PROCESSING ---
            valid_target_kps5 = (
                target_kps
                if (
                    target_kps is not None
                    and isinstance(target_kps, np.ndarray)
                    and target_kps.shape == (5, 2)
                    and bool(np.isfinite(target_kps).all())
                )
                else None
            )
            if (
                driving_kps is not None
                and hasattr(driving_kps, "__len__")
                and len(driving_kps) == 203
                and not np.all(driving_kps == 0)
            ):
                driving_lmk_crop = driving_kps
            else:
                _drv_bbox = np.array(
                    [0, 0, driving.shape[-1], driving.shape[-2]], dtype=np.float32
                )
                driving_lmk_crop = None
                if (
                    valid_target_kps5 is not None
                    and driving.shape[-2:] == target.shape[-2:]
                ):
                    _, driving_lmk_crop, _ = self.function_worker.run_detect_landmark(
                        driving,
                        bbox=_drv_bbox,
                        det_kpss=valid_target_kps5,
                        detect_mode="203",
                        score=0.5,
                        from_points=True,
                        use_mean_eyes=use_mean_eyes,
                    )
                if (
                    driving_lmk_crop is None
                    or not hasattr(driving_lmk_crop, "__len__")
                    or len(driving_lmk_crop) != 203
                ):
                    _, driving_lmk_crop, _ = self.function_worker.run_detect_landmark(
                        driving,
                        bbox=_drv_bbox,
                        det_kpss=[],
                        detect_mode="203",
                        score=0.5,
                        from_points=False,
                        use_mean_eyes=use_mean_eyes,
                    )
                if not control.get("VR180ModeEnableToggle", False):
                    print(
                        "[WARN] Could not get kps_203, running separate detection on driving face."
                    )

            if (
                driving_lmk_crop is None
                or not hasattr(driving_lmk_crop, "__len__")
                or len(driving_lmk_crop) != 203
            ):
                return target

            t256_face, interp_mode = self._get_transforms()

            # Warp driving face
            driving_face_512, _, _ = faceutil.warp_face_by_face_landmark_x(
                driving,
                driving_lmk_crop,
                dsize=512,
                scale=parameters.get("FaceExpressionCropScaleBothDecimalSlider", 2.3),
                vy_ratio=parameters.get(
                    "FaceExpressionVYRatioBothDecimalSlider", -0.125
                ),
                interpolation=interp_mode,
                use_mean_eyes=use_mean_eyes,
            )

            driving_face_256 = t256_face(driving_face_512)

            # Calculate Raw Ratios (Eyes/Lips openness)
            c_d_eyes_lst = faceutil.calc_eye_close_ratio(driving_lmk_crop[None])
            c_d_lip_lst = faceutil.calc_lip_close_ratio(driving_lmk_crop[None])

            # Extract Motion from Driving Face
            x_d_i_info = self.function_worker.lp_motion_extractor(
                driving_face_256, "Human-Face"
            )

            # --- TARGET FACE ---
            target = target.clamp(0, 255).type(torch.uint8)

            # Prefer symmetric from_points=True 203 detection seeded by target_kps when
            # supplied (matches PerformRecast & driving 203 crop), falling back to full bbox.
            _tgt_bbox = np.array(
                [0, 0, target.shape[-1], target.shape[-2]], dtype=np.float32
            )
            source_lmk = None
            if (
                target_kps is not None
                and isinstance(target_kps, np.ndarray)
                and target_kps.shape == (5, 2)
                and bool(np.isfinite(target_kps).all())
            ):
                _, source_lmk, _ = self.function_worker.run_detect_landmark(
                    target,
                    bbox=_tgt_bbox,
                    det_kpss=target_kps,
                    detect_mode="203",
                    score=0.5,
                    from_points=True,
                    use_mean_eyes=use_mean_eyes,
                )
            if (
                source_lmk is None
                or not hasattr(source_lmk, "__len__")
                or len(source_lmk) != 203
            ):
                _, source_lmk, _ = self.function_worker.run_detect_landmark(
                    target,
                    bbox=_tgt_bbox,
                    det_kpss=None,
                    detect_mode="203",
                    score=0.5,
                    from_points=False,
                    use_mean_eyes=use_mean_eyes,
                )

            if (
                source_lmk is None
                or not hasattr(source_lmk, "__len__")
                or len(source_lmk) != 203
            ):
                return target.type(torch.float32)

            target_face_512, M_o2c, M_c2o = faceutil.warp_face_by_face_landmark_x(
                target,
                source_lmk,
                dsize=512,
                scale=parameters.get("FaceExpressionCropScaleBothDecimalSlider", 2.3),
                vy_ratio=parameters.get(
                    "FaceExpressionVYRatioBothDecimalSlider", -0.125
                ),
                interpolation=interp_mode,
                use_mean_eyes=use_mean_eyes,
            )
            target_face_256 = t256_face(target_face_512)
            x_s_info = self.function_worker.lp_motion_extractor(
                target_face_256, "Human-Face"
            )

            # Prepare Target Features
            x_c_s = x_s_info["kp"]
            R_s = faceutil.get_rotation_matrix(
                x_s_info["pitch"], x_s_info["yaw"], x_s_info["roll"]
            )
            f_s = self.function_worker.lp_appearance_feature_extractor(
                target_face_256, "Human-Face"
            )
            x_s = faceutil.transform_keypoint(x_s_info)

            face_editor_type = parameters.get("FaceEditorTypeSelection", "Human-Face")

            # --- ZERO-TRANSLATION PRE-CALCULATION ---
            default_delta_raw = self.function_worker.lp_stitch(
                x_s, x_s, face_editor_type
            )
            default_delta_exp = default_delta_raw[..., :-2].reshape(x_s.shape[0], 21, 3)

            # --- INDICES DEFINITION ---
            brow_indices = [1, 2]  # Eyebrows (elevation, frowning)
            eye_indices = [11, 13, 15, 16, 18]  # Eyes (blinking, gaze direction)
            lip_indices = [3, 6, 12, 14, 17, 19, 20]  # Mouth (lips, smiling, opening)

            # --- Granular breakdown of "General" structural indices ---
            nose_indices = [5]  # Nose tip and bridge
            jaw_indices = [7]  # Lower jaw / chin (critical for talking)
            cheek_indices = [0, 4]  # Lower cheeks (squish when smiling)
            contour_indices = [8, 9]  # Side face contours / Jawline
            head_top_indices = [10]  # Upper forehead / head stability

            # Recombining them into a customizable General list.
            general_indices = []
            if parameters.get("FaceExpressionGeneralNoseToggle", True):
                general_indices.extend(nose_indices)
            if parameters.get("FaceExpressionGeneralJawToggle", True):
                general_indices.extend(jaw_indices)
            if parameters.get("FaceExpressionGeneralCheekToggle", True):
                general_indices.extend(cheek_indices)
            if parameters.get("FaceExpressionGeneralContourToggle", True):
                general_indices.extend(contour_indices)
            if parameters.get("FaceExpressionGeneralHeadToggle", True):
                general_indices.extend(head_top_indices)

            # Anchor
            R_anchor = R_s
            t_anchor = x_s_info["t"].clone()
            t_anchor[..., 2].fill_(0)
            scale_anchor = x_s_info["scale"]

            # Thread-safe, device-keyed cache for lp_lip_array (guarded if asset is missing)
            dev_key = str(self.models_processor.device)
            with self._lp_lip_cache_lock:
                lp_lip_array = self._cached_lp_lip_tensor.get(dev_key)
                if lp_lip_array is None:
                    raw_lip_array = self.function_worker.face_editors.lp_lip_array
                    if raw_lip_array is not None:
                        lp_lip_array = torch.from_numpy(raw_lip_array).to(
                            dtype=torch.float32, device=self.models_processor.device
                        )
                        self._cached_lp_lip_tensor[dev_key] = lp_lip_array
                    else:
                        lp_lip_array = torch.zeros(
                            (1, 21, 3),
                            dtype=torch.float32,
                            device=self.models_processor.device,
                        )

            # --- SHARED HELPER FUNCTION ---
            def get_component_motion(
                indices: list[int],
                driving_exp: torch.Tensor,
                multiplier: float,
                extra_delta: torch.Tensor | int | float = 0,
                is_relative: bool = False,
                neutral_ref: torch.Tensor | int | None = None,
                use_boost: bool = False,
                neutral_factor: float = 0.3,
            ) -> torch.Tensor:
                """
                Helper to calculate motion with 'Smart Dynamic Boost' and 'Neutral Factor'.

                - Openness Gate: Ignores closed eyes.
                - Yaw Falloff (Cosine Squared): Boosts strength (+25%) when facing forward,
                  and smoothly attenuates strength on profiles (>45 deg) to prevent fisheye limits.
                """
                delta_local = x_s_info["exp"].clone()
                force_camera_gaze = parameters.get(
                    "FaceExpressionCameraGazeToggle", False
                )

                # If we dampen the expression towards neutral, the retargeting offsets (extra_delta)
                # must be strictly dampened by the same ratio to prevent decoupled floating features.
                if isinstance(extra_delta, torch.Tensor) or extra_delta != 0:
                    extra_delta = extra_delta * neutral_factor

                # 1. COMPUTE BASE EXPRESSION DELTA (Relative or Absolute)
                if is_relative:
                    ref = neutral_ref if neutral_ref is not None else 0
                    if isinstance(ref, torch.Tensor) and ref.shape[-2] == 21:
                        ref_part = ref[..., indices, :]
                    else:
                        ref_part = ref

                    raw_diff = driving_exp[:, indices, :] - ref_part

                    boost_val = micro_expression_boost if use_boost else 1.0
                    if use_boost and boost_val > 1.0:
                        magnitude = torch.abs(raw_diff)
                        decay = torch.exp(-10.0 * magnitude)
                        noise_gate = torch.clamp(magnitude / 0.005, 0.0, 1.0)
                        dynamic_scale = 1.0 + (boost_val - 1.0) * decay * noise_gate
                        diff = raw_diff * dynamic_scale
                    else:
                        diff = raw_diff * boost_val

                    diff = diff * neutral_factor
                    delta_local[:, indices, :] = x_s_info["exp"][:, indices, :] + diff

                else:
                    target_exp = driving_exp[:, indices, :]
                    current_exp = x_s_info["exp"][:, indices, :]
                    delta_local[:, indices, :] = (
                        current_exp * (1 - neutral_factor) + target_exp * neutral_factor
                    )

                # 2. HYBRID GAZE STABILIZATION PIPELINE
                if 11 in indices and 15 in indices:
                    idx_11, idx_15 = indices.index(11), indices.index(15)

                    if force_camera_gaze:
                        import math

                        # --- A. OPENNESS GATE (Blink protection) ---
                        current_eye_openness = max(
                            c_d_eyes_lst[0][0], c_d_eyes_lst[0][1]
                        )
                        openness_gate = max(
                            0.0, min(1.0, (current_eye_openness - 0.15) / 0.07)
                        )

                        # --- B. YAW FALLOFF (Profile Attenuation & Frontal Boost) ---
                        # Extract the real-time horizontal rotation (Yaw) of the face
                        head_yaw_deg = faceutil.headpose_pred_to_degree(
                            x_s_info["yaw"]
                        ).item()
                        abs_yaw = abs(head_yaw_deg)

                        # Quadratic Cosine Falloff:
                        # 0° = 1.25x | 30° = ~0.93x | 45° = 0.62x | 60° = 0.31x
                        yaw_gate = 1.25 * (
                            math.cos(math.radians(min(abs_yaw, 90.0))) ** 2
                        )

                        # --- C. FETCH UI PARAMETERS & CALCULATE FINAL STRENGTH ---
                        ui_strength = parameters.get(
                            "FaceExpressionCameraGazeStrengthDecimalSlider", 0.50
                        )
                        vertical_offset_ui = parameters.get(
                            "FaceExpressionCameraGazeVerticalOffsetDecimalSlider",
                            0.0,
                        )

                        # Multiply constraints and STRICTLY CLAMP at 1.0 for the lerp function
                        active_strength = ui_strength * openness_gate * yaw_gate
                        active_strength = max(0.0, min(1.0, active_strength))

                        # Only process heavy math if the gaze lock has a tangible effect
                        if active_strength > 0.01:
                            # D. 3D Z-Axis Projection
                            cam_world = torch.tensor(
                                [0.0, 0.0, 1.0],
                                dtype=torch.float32,
                                device=delta_local.device,
                            )
                            R_inv = R_anchor.squeeze(0).transpose(0, 1)
                            cam_local = torch.matmul(R_inv, cam_world)

                            # E. DYNAMIC PERCEPTUAL COMPENSATION (Pitch)
                            head_pitch_deg = faceutil.headpose_pred_to_degree(
                                x_s_info["pitch"]
                            ).item()
                            auto_perceptual_offset = head_pitch_deg * -0.0003

                            # F. CALCULATE IDEAL ABSOLUTE LATENTS
                            ideal_gaze_x = cam_local[0].item() * 0.035
                            ideal_gaze_y = (
                                (cam_local[1].item() * 0.020)
                                + auto_perceptual_offset
                                + (vertical_offset_ui * 0.015)
                            )

                            # G. STRICT SOFT CLAMPING (Prevents mesh tearing)
                            safe_ideal_x = (
                                0.040 * math.tanh(ideal_gaze_x / 0.040)
                                if ideal_gaze_x != 0
                                else 0.0
                            )
                            safe_ideal_y = (
                                0.020 * math.tanh(ideal_gaze_y / 0.020)
                                if ideal_gaze_y != 0
                                else 0.0
                            )

                            safe_ideal_x_t = torch.tensor(
                                safe_ideal_x,
                                dtype=torch.float32,
                                device=delta_local.device,
                            )
                            safe_ideal_y_t = torch.tensor(
                                safe_ideal_y,
                                dtype=torch.float32,
                                device=delta_local.device,
                            )

                            # H. SAVE INTENDED Y FOR EYELID CALCULATION
                            intended_y_11 = delta_local[:, 11, 1].clone()
                            intended_y_15 = delta_local[:, 15, 1].clone()

                            # I. PURE INTERPOLATION (Using the modulated strength)
                            delta_local[:, 11, 0] = torch.lerp(
                                delta_local[:, 11, 0], safe_ideal_x_t, active_strength
                            )
                            delta_local[:, 15, 0] = torch.lerp(
                                delta_local[:, 15, 0], safe_ideal_x_t, active_strength
                            )

                            delta_local[:, 11, 1] = torch.lerp(
                                delta_local[:, 11, 1], safe_ideal_y_t, active_strength
                            )
                            delta_local[:, 15, 1] = torch.lerp(
                                delta_local[:, 15, 1], safe_ideal_y_t, active_strength
                            )

                            # J. SOFT EYELID COMPENSATION
                            if 13 in indices and 16 in indices:
                                shift_y_11 = delta_local[:, 11, 1] - intended_y_11
                                shift_y_15 = delta_local[:, 15, 1] - intended_y_15

                                delta_local[:, 13, 1] += shift_y_11 * 0.35
                                delta_local[:, 16, 1] += shift_y_15 * 0.35

                    else:
                        # --- FALLBACK: Standard Dampening ---
                        if is_relative:
                            gaze_dampening = 0.50
                            delta_local[:, 11, 0] = x_s_info["exp"][:, 11, 0] + (
                                diff[:, idx_11, 0] * gaze_dampening
                            )
                            delta_local[:, 15, 0] = x_s_info["exp"][:, 15, 0] + (
                                diff[:, idx_15, 0] * gaze_dampening
                            )
                        else:
                            gaze_x_blend = 0.60
                            delta_local[:, 11, 0] = torch.lerp(
                                current_exp[:, idx_11, 0],
                                target_exp[:, idx_11, 0],
                                gaze_x_blend,
                            )
                            delta_local[:, 15, 0] = torch.lerp(
                                current_exp[:, idx_15, 0],
                                target_exp[:, idx_15, 0],
                                gaze_x_blend,
                            )

                # 3. PROJECTION & REFINEMENT
                x_proj = scale_anchor * (x_c_s @ R_anchor + delta_local) + t_anchor
                raw_delta = self.function_worker.lp_stitch(
                    x_s, x_proj, face_editor_type
                )
                refinement_exp = raw_delta[..., :-2].reshape(x_s.shape[0], 21, 3)

                x_target = x_proj + (refinement_exp - default_delta_exp) + extra_delta
                return (x_target - x_s) * multiplier

            def merge_eye_motion_candidates(
                relative_motion: torch.Tensor,
                absolute_motion: torch.Tensor,
                normalize_eyes_enabled: bool = False,
            ) -> torch.Tensor:
                """
                Relative Lids + Retargeted Gaze eye merge:
                - keep horizontal gaze direction from the absolute + retargeted eye motion
                - keep eyelid/blink shape from the relative eye motion
                - blend back some retargeted vertical lid motion so Normalize Eyes
                  and Eyes Multiplier still have visible influence
                """
                merged_motion = relative_motion.clone()

                # --- GAZE PRECISION (X-Axis) ---
                # 50% Absolute provides enough authority to direct the iris precisely,
                # while leaving 50% Relative to prevent IPD tearing on profile angles.
                gaze_blend = 0.50
                merged_motion[:, 11, 0] = torch.lerp(
                    relative_motion[:, 11, 0], absolute_motion[:, 11, 0], gaze_blend
                )
                merged_motion[:, 15, 0] = torch.lerp(
                    relative_motion[:, 15, 0], absolute_motion[:, 15, 0], gaze_blend
                )

                # Vertical eye motion carries both lid state and some gaze drift.
                # Blend a limited amount of the retargeted branch back in so the
                # shipped mode still benefits from Normalize Eyes / Eyes Multiplier
                # without losing the relative eyelid feel that made it useful.
                eyelid_blend = 0.45 if normalize_eyes_enabled else 0.30
                eye_center_blend = 0.35 if normalize_eyes_enabled else 0.20

                # 11, 15: Eye Centers (Iris vertical position & depth)
                for idx in (11, 15):
                    merged_motion[:, idx, 1] = torch.lerp(
                        relative_motion[:, idx, 1],
                        absolute_motion[:, idx, 1],
                        eye_center_blend,
                    )
                    merged_motion[:, idx, 2] = torch.lerp(
                        relative_motion[:, idx, 2],
                        absolute_motion[:, idx, 2],
                        eye_center_blend,
                    )

                # 13, 16: Eyelids (Blink & Squint)
                for idx in (13, 16):
                    merged_motion[:, idx, 1] = torch.lerp(
                        relative_motion[:, idx, 1],
                        absolute_motion[:, idx, 1],
                        eyelid_blend,
                    )
                    merged_motion[:, idx, 2] = torch.lerp(
                        relative_motion[:, idx, 2],
                        absolute_motion[:, idx, 2],
                        eyelid_blend,
                    )

                return merged_motion

            accumulated_motion = torch.zeros_like(x_s)

            # --- MODE PROCESSING ---
            if mode == "Simple":
                # SIMPLE MODE
                driving_multiplier = parameters.get(
                    "FaceExpressionFriendlyFactorDecimalSlider", 1.0
                )

                # PARAMETER: Neutral Expression Factor
                neutral_factor = parameters.get(
                    "FaceExpressionNeutralDecimalSlider", 1.0
                )

                animation_region = parameters.get(
                    "FaceExpressionAnimationRegionSelection", "all"
                )
                if not animation_region:
                    animation_region = "all"

                has_eyes = "eyes" in animation_region or "all" in animation_region
                has_lips = "lips" in animation_region or "all" in animation_region

                # Lip Normalization Logic (Optional)
                # Closes an already-open source mouth to neutral (0.0) before adding
                # relative driving motion so open-mouth deltas do not stack ("joker mouth").
                flag_normalize_lip = parameters.get(
                    "FaceExpressionNormalizeLipsEnableToggle", True
                )
                lip_normalize_threshold = float(
                    parameters.get(
                        "FaceExpressionNormalizeLipsThresholdDecimalSlider", 0.03
                    )
                )
                lip_norm_delta = 0
                if flag_normalize_lip and source_lmk is not None:
                    c_s_lip_val = float(
                        faceutil.calc_lip_close_ratio(source_lmk[None])[0][0]
                    )
                    if (
                        np.isfinite(c_s_lip_val)
                        and c_s_lip_val >= lip_normalize_threshold
                    ):
                        combined_lip_ratio_zero = faceutil.calc_combined_lip_ratio(
                            [0.0], source_lmk, device=self.models_processor.device
                        )
                        lip_norm_delta = self.function_worker.lp_retarget_lip(
                            x_s, combined_lip_ratio_zero, face_editor_type
                        )

                if has_eyes:
                    accumulated_motion += get_component_motion(
                        eye_indices,
                        x_d_i_info["exp"],
                        driving_multiplier,
                        is_relative=True,
                        use_boost=False,
                        neutral_factor=neutral_factor,
                    )

                if has_lips:
                    accumulated_motion += get_component_motion(
                        lip_indices,
                        x_d_i_info["exp"],
                        driving_multiplier,
                        extra_delta=lip_norm_delta,
                        is_relative=True,
                        neutral_ref=lp_lip_array,
                        use_boost=False,
                        neutral_factor=neutral_factor,
                    )

            else:
                # ADVANCED MODE
                driving_multiplier_eyes = parameters.get(
                    "FaceExpressionFriendlyFactorEyesDecimalSlider", 1.0
                )
                driving_multiplier_lips = parameters.get(
                    "FaceExpressionFriendlyFactorLipsDecimalSlider", 1.0
                )
                driving_multiplier_brows = parameters.get(
                    "FaceExpressionFriendlyFactorBrowsDecimalSlider", 1.0
                )
                driving_multiplier_general = parameters.get(
                    "FaceExpressionFriendlyFactorGeneralDecimalSlider", 1.0
                )

                flag_activate_eyes = parameters.get("FaceExpressionEyesToggle", False)
                flag_activate_lips = parameters.get("FaceExpressionLipsToggle", False)
                flag_activate_brows = parameters.get("FaceExpressionBrowsToggle", False)
                flag_activate_general = parameters.get(
                    "FaceExpressionGeneralToggle", False
                )

                flag_relative_eyes = parameters.get(
                    "FaceExpressionRelativeEyesToggle", False
                )
                flag_retarget_eyes = parameters.get(
                    "FaceExpressionRetargetingEyesBothEnableToggle", False
                )
                flag_stable_gaze_eyes = parameters.get(
                    "FaceExpressionStableGazeEyesToggle", False
                )
                flag_relative_lips = parameters.get(
                    "FaceExpressionRelativeLipsToggle", False
                )
                flag_relative_brows = parameters.get(
                    "FaceExpressionRelativeBrowsToggle", False
                )
                flag_relative_general = parameters.get(
                    "FaceExpressionRelativeGeneralToggle", False
                )

                flag_normalize_eyes = parameters.get(
                    "FaceExpressionNormalizeEyesBothEnableToggle", True
                )
                eyes_normalize_threshold = parameters.get(
                    "FaceExpressionNormalizeEyesThresholdBothDecimalSlider", 0.40
                )
                eyes_normalize_max = parameters.get(
                    "FaceExpressionNormalizeEyesMaxBothDecimalSlider", 0.50
                )

                # PARAMETER: Neutral Expression Factor
                neutral_factor_eyes = parameters.get(
                    "FaceExpressionNeutral_EyesDecimalSlider", 0.3
                )
                neutral_factor_lips = parameters.get(
                    "FaceExpressionNeutral_LipsDecimalSlider", 0.3
                )
                neutral_factor_brows = parameters.get(
                    "FaceExpressionNeutral_BrowsDecimalSlider", 0.3
                )
                neutral_factor_general = parameters.get(
                    "FaceExpressionNeutral_GeneralDecimalSlider", 0.3
                )

                # --- EYE NORMALIZATION PRE-PROCESSING ---
                # Default baseline is the raw driving ratio
                eyes_target_array = c_d_eyes_lst

                if flag_normalize_eyes and source_lmk is not None:
                    # Check if the overall eye openness exceeds the user's threshold
                    current_max_openness = max(c_d_eyes_lst[0][0], c_d_eyes_lst[0][1])

                    if current_max_openness > eyes_normalize_threshold:
                        # Clamp both eyes independently to the max allowed value
                        # This prevents the "surprised" look while preserving winks
                        eyes_target_array = np.array(
                            [
                                [
                                    min(c_d_eyes_lst[0][0], eyes_normalize_max),
                                    min(c_d_eyes_lst[0][1], eyes_normalize_max),
                                ]
                            ],
                            dtype=np.float32,
                        )

                if flag_activate_eyes:
                    eyes_retarget_delta = 0
                    if flag_retarget_eyes:
                        eye_mult = parameters.get(
                            "FaceExpressionRetargetingEyesMultiplierBothDecimalSlider",
                            1.0,
                        )
                        eye_bias = float(
                            parameters.get(
                                "FaceExpressionRetargetingEyesBiasBothDecimalSlider",
                                0.0,
                            )
                        )

                        # 1. Get Independent Tensors for each eye to feed into the MLPs
                        ratio_left, ratio_right = faceutil.calc_independent_eye_ratios(
                            eyes_target_array,
                            source_lmk,
                            device=self.models_processor.device,
                        )

                        left_input = ratio_left * eye_mult
                        right_input = ratio_right * eye_mult
                        if eye_bias != 0.0:
                            # Apply additive openness bias ONLY to the target driving column
                            # (col 2), leaving source eye openness ratios (cols 0:2) intact
                            # so the retargeting MLP produces the intended open/close shift.
                            left_input = left_input.clone()
                            right_input = right_input.clone()
                            left_input[:, 2] = torch.clamp(
                                left_input[:, 2] + eye_bias, min=0.0
                            )
                            right_input[:, 2] = torch.clamp(
                                right_input[:, 2] + eye_bias, min=0.0
                            )

                        # 2. Double MLP Inference
                        delta_left_sym = self.function_worker.lp_retarget_eye(
                            x_s, left_input, face_editor_type
                        )
                        delta_right_sym = self.function_worker.lp_retarget_eye(
                            x_s, right_input, face_editor_type
                        )

                        # 3. Latent Splicing: Stitch Left and Right expressions
                        # Indices: 15 (Right pupil/center), 16 (Right eyelid)
                        eyes_retarget_delta = delta_left_sym.clone()
                        eyes_retarget_delta[:, [15, 16], :] = delta_right_sym[
                            :, [15, 16], :
                        ]

                    if (
                        flag_stable_gaze_eyes
                        and flag_relative_eyes
                        and flag_retarget_eyes
                    ):
                        relative_eye_motion = get_component_motion(
                            eye_indices,
                            x_d_i_info["exp"],
                            1.0,
                            is_relative=True,
                            neutral_ref=0,
                            use_boost=True,
                            neutral_factor=neutral_factor_eyes,
                        )
                        absolute_retarget_eye_motion = get_component_motion(
                            eye_indices,
                            x_d_i_info["exp"],
                            1.0,
                            extra_delta=eyes_retarget_delta,
                            is_relative=False,
                            neutral_ref=0,
                            use_boost=True,
                            neutral_factor=neutral_factor_eyes,
                        )
                        accumulated_motion += (
                            merge_eye_motion_candidates(
                                relative_eye_motion,
                                absolute_retarget_eye_motion,
                                normalize_eyes_enabled=flag_normalize_eyes,
                            )
                            * driving_multiplier_eyes
                        )
                    else:
                        accumulated_motion += get_component_motion(
                            eye_indices,
                            x_d_i_info["exp"],
                            driving_multiplier_eyes,
                            extra_delta=eyes_retarget_delta,
                            is_relative=flag_relative_eyes,
                            neutral_ref=0,
                            use_boost=True,
                            neutral_factor=neutral_factor_eyes,
                        )

                if flag_activate_lips:
                    lips_retarget_delta = 0
                    lip_norm_delta = 0
                    flag_retarget_lips = parameters.get(
                        "FaceExpressionRetargetingLipsBothEnableToggle", False
                    )
                    flag_normalize_lip_both = parameters.get(
                        "FaceExpressionNormalizeLipsBothEnableToggle", False
                    )
                    lip_normalize_threshold_both = float(
                        parameters.get(
                            "FaceExpressionNormalizeLipsThresholdBothDecimalSlider",
                            0.03,
                        )
                    )

                    # Normalize Lips closes an already-open source mouth toward neutral (0.0)
                    # before relative driving motion is added, preventing stacked/joker mouths.
                    # Pure absolute retargeting already maps c_s_lip -> c_d_lip directly.
                    if (
                        flag_normalize_lip_both
                        and source_lmk is not None
                        and (flag_relative_lips or not flag_retarget_lips)
                    ):
                        c_s_lip_val = float(
                            faceutil.calc_lip_close_ratio(source_lmk[None])[0][0]
                        )
                        if (
                            np.isfinite(c_s_lip_val)
                            and c_s_lip_val >= lip_normalize_threshold_both
                        ):
                            combined_lip_ratio_zero = faceutil.calc_combined_lip_ratio(
                                [0.0], source_lmk, device=self.models_processor.device
                            )
                            lip_norm_delta = self.function_worker.lp_retarget_lip(
                                x_s, combined_lip_ratio_zero, face_editor_type
                            )

                    if flag_retarget_lips and source_lmk is not None:
                        lip_mult = parameters.get(
                            "FaceExpressionRetargetingLipsMultiplierBothDecimalSlider",
                            1.0,
                        )
                        c_d_lip = faceutil.calc_combined_lip_ratio(
                            c_d_lip_lst, source_lmk, device=self.models_processor.device
                        )
                        lips_retarget_delta = self.function_worker.lp_retarget_lip(
                            x_s, c_d_lip * lip_mult, face_editor_type
                        )

                    if flag_relative_lips and flag_retarget_lips:
                        # 1. Pure Relative Branch: Captures shape (smirk, width, pout) on X-axis
                        relative_lip_motion = get_component_motion(
                            lip_indices,
                            x_d_i_info["exp"],
                            1.0,
                            extra_delta=lip_norm_delta,
                            is_relative=True,
                            neutral_ref=lp_lip_array,
                            use_boost=True,
                            neutral_factor=neutral_factor_lips,
                        )

                        # 2. Pure Absolute Branch: Captures precise jaw drop and mouth opening on Y/Z-axis
                        absolute_retarget_lip_motion = get_component_motion(
                            lip_indices,
                            x_d_i_info["exp"],
                            1.0,
                            extra_delta=lips_retarget_delta,
                            is_relative=False,
                            neutral_ref=lp_lip_array,
                            use_boost=True,
                            neutral_factor=neutral_factor_lips,
                        )

                        # 3. Structural Decoupling Merge (Softened)
                        # We use Lerp to blend Relative and Absolute on the Y axis.
                        # 0.5 means 50% relative influence, 50% retargeting influence.
                        merged_lip_motion = relative_lip_motion.clone()
                        blend_factor = 0.50

                        for idx in lip_indices:
                            merged_lip_motion[:, idx, 1] = torch.lerp(
                                relative_lip_motion[:, idx, 1],
                                absolute_retarget_lip_motion[:, idx, 1],
                                blend_factor,
                            )
                            merged_lip_motion[:, idx, 2] = absolute_retarget_lip_motion[
                                :, idx, 2
                            ]  # Depth stays absolute

                        accumulated_motion += (
                            merged_lip_motion * driving_multiplier_lips
                        )
                    else:
                        # Standard behavior if only one mode (or neither) is used
                        lip_extra_delta = (
                            lips_retarget_delta
                            if flag_retarget_lips
                            else lip_norm_delta
                        )
                        accumulated_motion += get_component_motion(
                            lip_indices,
                            x_d_i_info["exp"],
                            driving_multiplier_lips,
                            extra_delta=lip_extra_delta,
                            is_relative=flag_relative_lips,
                            neutral_ref=lp_lip_array,
                            use_boost=True,
                            neutral_factor=neutral_factor_lips,
                        )

                if flag_activate_brows:
                    accumulated_motion += get_component_motion(
                        brow_indices,
                        x_d_i_info["exp"],
                        driving_multiplier_brows,
                        is_relative=flag_relative_brows,
                        neutral_ref=0,
                        use_boost=True,
                        neutral_factor=neutral_factor_brows,
                    )

                if flag_activate_general and len(general_indices) > 0:
                    accumulated_motion += get_component_motion(
                        general_indices,
                        x_d_i_info["exp"],
                        driving_multiplier_general,
                        is_relative=flag_relative_general,
                        neutral_ref=0,
                        use_boost=True,
                        neutral_factor=neutral_factor_general,
                    )

            # --- GENERATE FINAL IMAGE ---
            x_d_i_new = x_s + accumulated_motion

            out = self.function_worker.lp_warp_decode(
                f_s, x_s, x_d_i_new, face_editor_type
            )
            out = torch.squeeze(out).clamp_(0, 1)

            # --- PASTE BACK ---
            dsize = (target.shape[1], target.shape[2])

            # 1. Create a tracking mask, shaving 2 pixels off the outer edge to
            # prevent Kornia's bilinear boundary interpolation from creating a seam.
            warp_mask = torch.zeros(
                (1, out.shape[1], out.shape[2]), dtype=out.dtype, device=out.device
            )
            warp_mask[:, 2:-2, 2:-2] = 1.0
            warp_mask = self._apply_kornia_warp(warp_mask, M_c2o, dsize)

            # 2. Warp the edited face back to the target's coordinate space
            out = self._apply_kornia_warp(out, M_c2o, dsize)
            out = out.mul_(255.0).clamp_(0, 255)

            # 3. Composite over the original target to preserve the outer background pixels!
            target_float = target.type(torch.float32)
            out = out * warp_mask + target_float * (1.0 - warp_mask)

        return out.type(torch.float32)

    @torch.no_grad()
    def apply_perform_recast(
        self,
        driving: torch.Tensor,
        target: torch.Tensor,
        parameters: dict,
        control: dict,
        driving_kps: np.ndarray | None = None,
        target_kps: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Transfer expression onto the swapped face using PerformRecast.

        This is the "Recast" mode of the Face Expression Restorer. Unlike the
        LivePortrait path it uses the PerformRecast 49-keypoint sub-networks
        (appearance F, motion M, warping W, SPADE generator G) and composes the
        expression with either the Enhancement (additive delta) or Replacement
        (absolute driving expression with source-side identity blending) mode.

        Args:
            driving: The original pre-swap face tensor (source of expression).
            target: The swapped face tensor (identity/pose to preserve).
            parameters: Dictionary containing UI parameters.
            control: UI control dictionary.
            driving_kps: Optional pre-computed 203-point driving landmarks.
            target_kps: Optional 5-point landmarks in the crop coordinate space
                used for symmetric ``from_points=True`` 203-landmark detection.

        Returns:
            torch.Tensor: The expression-recast face image (float32, [0,255]).
        """
        import contextlib

        # Use the current stream (see apply_face_expression_restorer for why a
        # per-frame cuda.Stream() fragments the allocator).
        mp = getattr(self, "models_processor", None)
        local_stream = (
            torch.cuda.current_stream(getattr(mp, "gpu_id", 0))
            if getattr(mp, "device_type", "cuda") == "cuda"
            and torch.cuda.is_available()
            else None
        )
        stream_context = (
            torch.cuda.stream(local_stream)
            if local_stream
            else contextlib.nullcontext()
        )

        # Eagerly load (and build TensorRT engines for) all four sub-networks so
        # the build dialog is shown for every PerformRecast model, not just the
        # ones that happen to need a lazy first-run build.
        try:
            self.function_worker.perform_recast_prewarm()
            with stream_context, torch.no_grad():
                return self._apply_perform_recast_body(
                    driving,
                    target,
                    parameters,
                    control,
                    driving_kps=driving_kps,
                    target_kps=target_kps,
                )
        except RuntimeError as e:
            print(f"[WARN] PerformRecast failed ({e}); returning unmodified face.")
            return target.to(dtype=torch.float32)

    def _apply_perform_recast_body(
        self,
        driving: torch.Tensor,
        target: torch.Tensor,
        parameters: dict,
        control: dict,
        driving_kps: np.ndarray | None = None,
        target_kps: np.ndarray | None = None,
    ) -> torch.Tensor:
        if True:
            use_mean_eyes = control.get("LandmarkMeanEyesToggle", False)

            mode = parameters.get("RecastModeSelection", "Replacement")
            if isinstance(mode, str):
                mode = mode.strip()
            factor = float(parameters.get("RecastExpressionFactorDecimalSlider", 1.0))
            region = parameters.get("RecastAnimationRegionSelection", "all")
            eye_weight = float(
                parameters.get("RecastEyeDrivingWeightDecimalSlider", 1.0)
            )
            lip_weight = float(
                parameters.get("RecastLipDrivingWeightDecimalSlider", 1.0)
            )
            brows_weight = float(
                parameters.get("RecastBrowsDrivingWeightDecimalSlider", 1.0)
            )
            cheeks_weight = float(
                parameters.get("RecastCheeksDrivingWeightDecimalSlider", 0.20)
            )
            jaw_weight = float(
                parameters.get("RecastJawDrivingWeightDecimalSlider", 0.15)
            )
            feather_amount = float(
                parameters.get("RecastPasteBackFeatherDecimalSlider", 0.0)
            )
            structural_blend = float(
                parameters.get("RecastRelativeStructuralBlendDecimalSlider", 0.50)
            )
            crop_scale = float(
                parameters.get(
                    "RecastCropScaleDecimalSlider",
                    parameters.get("FaceExpressionCropScaleBothDecimalSlider", 1.5),
                )
            )
            vy_ratio = float(
                parameters.get("FaceExpressionVYRatioBothDecimalSlider", -0.125)
            )
            t256_face, interp_mode = self._get_transforms()

            # Detection bboxes are derived from the actual tensor size rather
            # than hardcoded to 512. In VR180 mode the face tensor handed to
            # Recast is not guaranteed to be exactly 512x512, and a mismatched
            # bbox produced degenerate landmarks / crops.
            d_h, d_w = int(driving.shape[-2]), int(driving.shape[-1])
            t_h, t_w = int(target.shape[-2]), int(target.shape[-1])
            valid_target_kps5: np.ndarray | None = (
                target_kps
                if (
                    target_kps is not None
                    and isinstance(target_kps, np.ndarray)
                    and target_kps.shape == (5, 2)
                    and np.all(np.isfinite(target_kps))
                )
                else None
            )

            # --- DRIVING FACE (source of expression) ---
            if (
                driving_kps is not None
                and hasattr(driving_kps, "__len__")
                and len(driving_kps) == 203
                and not np.all(driving_kps == 0)
            ):
                driving_lmk_crop = driving_kps
            else:
                driving_lmk_crop = None
                if valid_target_kps5 is not None and (d_h, d_w) == (t_h, t_w):
                    _, driving_lmk_crop, _ = self.function_worker.run_detect_landmark(
                        driving,
                        bbox=np.array([0, 0, d_w, d_h], dtype=np.float32),
                        det_kpss=valid_target_kps5,
                        detect_mode="203",
                        score=0.5,
                        from_points=True,
                        use_mean_eyes=use_mean_eyes,
                    )
                if (
                    driving_lmk_crop is None
                    or not hasattr(driving_lmk_crop, "__len__")
                    or len(driving_lmk_crop) != 203
                ):
                    _, driving_lmk_crop, _ = self.function_worker.run_detect_landmark(
                        driving,
                        bbox=np.array([0, 0, d_w, d_h], dtype=np.float32),
                        det_kpss=[],
                        detect_mode="203",
                        score=0.5,
                        from_points=False,
                        use_mean_eyes=use_mean_eyes,
                    )

            if (
                driving_lmk_crop is None
                or not hasattr(driving_lmk_crop, "__len__")
                or len(driving_lmk_crop) != 203
            ):
                return target

            driving_face_512, _, _ = faceutil.warp_face_by_face_landmark_x(
                driving,
                driving_lmk_crop,
                dsize=512,
                scale=crop_scale,
                vy_ratio=vy_ratio,
                interpolation=interp_mode,
                # Replicate edge pixels instead of filling out-of-bounds samples
                # with black — prevents all-black face crops when the crop window
                # extends past the image (the VR180 black-crop bug).
                padding_mode="border",
                use_mean_eyes=use_mean_eyes,
            )
            driving_face_256 = t256_face(driving_face_512)

            x_d_info = self.function_worker.perform_recast_motion(driving_face_256)
            exp_d = x_d_info["exp"]

            # --- TARGET FACE (identity / pose to preserve) ---
            target = target.clamp(0, 255).type(torch.uint8)
            target_det_kpss5: np.ndarray | None = valid_target_kps5
            if target_det_kpss5 is None and (t_h, t_w) == (d_h, d_w):
                derived_5 = faceutil.convert_face_landmark_203_to_5(
                    driving_lmk_crop, use_mean_eyes=use_mean_eyes
                )
                if (
                    isinstance(derived_5, np.ndarray)
                    and derived_5.shape == (5, 2)
                    and np.all(np.isfinite(derived_5))
                ):
                    target_det_kpss5 = derived_5

            source_lmk = None
            if target_det_kpss5 is not None:
                _, source_lmk, _ = self.function_worker.run_detect_landmark(
                    target,
                    bbox=np.array([0, 0, t_w, t_h], dtype=np.float32),
                    det_kpss=target_det_kpss5,
                    detect_mode="203",
                    score=0.5,
                    from_points=True,
                    use_mean_eyes=use_mean_eyes,
                )
            if (
                source_lmk is None
                or not hasattr(source_lmk, "__len__")
                or len(source_lmk) != 203
            ):
                _, source_lmk, _ = self.function_worker.run_detect_landmark(
                    target,
                    bbox=np.array([0, 0, t_w, t_h], dtype=np.float32),
                    det_kpss=None,
                    detect_mode="203",
                    score=0.5,
                    from_points=False,
                    use_mean_eyes=use_mean_eyes,
                )
            if (
                source_lmk is None
                or not hasattr(source_lmk, "__len__")
                or len(source_lmk) != 203
            ):
                return target.type(torch.float32)

            target_face_512, M_o2c, M_c2o = faceutil.warp_face_by_face_landmark_x(
                target,
                source_lmk,
                dsize=512,
                scale=crop_scale,
                vy_ratio=vy_ratio,
                interpolation=interp_mode,
                padding_mode="border",
                use_mean_eyes=use_mean_eyes,
            )
            target_face_256 = t256_face(target_face_512)

            # Source motion + appearance. Appearance (F) takes the 512 crop.
            x_s_info = self.function_worker.perform_recast_motion(target_face_256)
            source_info = self.function_worker.perform_recast_build_source_info(
                x_s_info
            )
            f_s = self.function_worker.perform_recast_extract_appearance(
                target_face_512
            )

            # --- COMPOSE + GENERATE ---
            x_d_i = self.function_worker.perform_recast_compose_driven_keypoints(
                source_info,
                exp_d,
                mode=mode,
                factor=factor,
                region=region,
                eye_driving_weight=eye_weight,
                lip_driving_weight=lip_weight,
                brows_driving_weight=brows_weight,
                cheeks_driving_weight=cheeks_weight,
                jaw_driving_weight=jaw_weight,
                structural_blend=structural_blend,
            )
            out = self.function_worker.perform_recast_warp_decode(
                f_s, source_info["x_s"], x_d_i
            )
            out = torch.squeeze(out)

            # --- DEGENERATE-OUTPUT GUARD ---
            # The PerformRecast generator can emit an all-black (or NaN/Inf)
            # frame when it is fed an out-of-distribution crop (e.g. a too-tight
            # crop scale, or an extreme keypoint pose that overflows the fp16
            # warp). Rather than paste a black face into the result, fall back to
            # the un-recast swap for this frame so the output stays clean.
            if not torch.isfinite(out).all() or ((out < 0.02).float().mean() > 0.9):
                return target.type(torch.float32)
            out = out.clamp_(0, 1)

            # --- PASTE BACK ---
            # Optionally feather the crop border so the recast face blends into
            # the surrounding swap instead of showing a hard 512-crop seam. The
            # border falls back to the underlying swapped-face crop (not black),
            # so this only affects the edge transition, never identity.
            recast_lock = getattr(self, "_recast_cache_lock", None)
            if recast_lock is None:
                recast_lock = threading.Lock()
                self._recast_cache_lock = recast_lock
            dev_key = str(out.device)

            if feather_amount > 0.0:
                fade = max(1, int(round(feather_amount * 256)))
                feather_key = (fade, dev_key)

                # 1. Fetch or Create Cached Mask (device-keyed & bounded)
                with recast_lock:
                    paste_mask = self._recast_feather_masks.get(feather_key)
                    if paste_mask is not None and isinstance(
                        self._recast_feather_masks, OrderedDict
                    ):
                        self._recast_feather_masks.move_to_end(feather_key)
                if paste_mask is None:
                    # The SPADE generator output is always strictly 512x512
                    new_mask = faceutil.create_faded_inner_mask(
                        (512, 512),
                        border_thickness=0,
                        fade_thickness=fade,
                        blur_radius=3,
                        device=out.device,
                    ).unsqueeze(0)
                    max_entries = getattr(self, "_recast_feather_masks_max_size", 16)
                    with recast_lock:
                        self._recast_feather_masks[feather_key] = new_mask
                        if isinstance(self._recast_feather_masks, OrderedDict):
                            self._recast_feather_masks.move_to_end(feather_key)
                            while len(self._recast_feather_masks) > max_entries:
                                self._recast_feather_masks.popitem(last=False)
                        paste_mask = new_mask

                tgt01 = (target_face_512.to(out.dtype) / 255.0).clamp_(0, 1)

                # 2. Fused Hardware Lerp (Eliminates intermediate temporary tensors)
                out = torch.lerp(tgt01, out, paste_mask)

            # --- PASTE BACK ---
            dsize = (target.shape[1], target.shape[2])

            # 1. OPTIMIZED: Cache the base 512x512 tracking mask per device.
            # Avoids running torch.zeros() and slicing every single frame.
            base_masks = getattr(self, "_recast_base_warp_masks", None)
            if base_masks is None:
                base_masks = {}
                self._recast_base_warp_masks = base_masks
            with recast_lock:
                base_mask = base_masks.get(dev_key)
            if base_mask is None:
                base_mask = torch.zeros(
                    (1, 512, 512), dtype=torch.float32, device=out.device
                )
                base_mask[:, 2:-2, 2:-2] = 1.0
                with recast_lock:
                    base_masks[dev_key] = base_mask

            warp_mask = self._apply_kornia_warp(base_mask, M_c2o, dsize)

            # 2. Warp the edited face back to the target's coordinate space
            out = self._apply_kornia_warp(out, M_c2o, dsize)
            out = out.mul_(255.0).clamp_(0, 255)

            # 3. OPTIMIZED: Hardware-Fused Lerp Compositing
            # Eliminates 3 full-frame tensor allocations (no `1.0 - mask`, no multiple math tensors).
            # This directly frees up the CUDA memory bus for the worker threads.
            target_float = target.to(dtype=torch.float32, non_blocking=True)
            out = torch.lerp(target_float, out, warp_mask)

        return out

    @torch.no_grad()
    def swap_edit_face_core(
        self,
        img: torch.Tensor,
        swap_restorecalc: torch.Tensor,
        parameters: dict,
        control: dict,
        target_kps: np.ndarray | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Applies Face Editor manipulations (Pose, Gaze, Expression) to the face via manual sliders.
        Optimized: Centralized GPU warp pasting.

        Args:
            img: The original image/frame.
            swap_restorecalc: The reference face for detection.
            parameters: Global parameters dictionary.
            control: UI control dictionary.

        Returns:
            torch.Tensor: The manipulated face image.
        """
        use_mean_eyes = control.get("LandmarkMeanEyesToggle", False)
        t256_face, interp_mode = self._get_transforms()

        if parameters["FaceEditorEnableToggle"]:
            # SETUP THE ASYNCHRONOUS CONTEXT
            import contextlib

            mp = getattr(self, "models_processor", None)
            local_stream = (
                torch.cuda.current_stream(getattr(mp, "gpu_id", 0))
                if getattr(mp, "device_type", "cuda") == "cuda"
                and torch.cuda.is_available()
                else None
            )
            stream_context = (
                torch.cuda.stream(local_stream)
                if local_stream
                else contextlib.nullcontext()
            )

            with stream_context, torch.no_grad():
                init_source_eye_ratio = 0.0
                init_source_lip_ratio = 0.0

                # Detection: prefer from_points=True seeded by target_kps when provided,
                # falling back cleanly to full-crop bbox detection.
                _edit_bbox = np.array(
                    [
                        0,
                        0,
                        swap_restorecalc.shape[-1],
                        swap_restorecalc.shape[-2],
                    ],
                    dtype=np.float32,
                )
                lmk_crop = None
                if (
                    target_kps is not None
                    and isinstance(target_kps, np.ndarray)
                    and target_kps.shape == (5, 2)
                    and bool(np.isfinite(target_kps).all())
                ):
                    _, lmk_crop, _ = self.function_worker.run_detect_landmark(
                        swap_restorecalc,
                        bbox=_edit_bbox,
                        det_kpss=target_kps,
                        detect_mode="203",
                        score=0.5,
                        from_points=True,
                        use_mean_eyes=use_mean_eyes,
                    )
                if (
                    lmk_crop is None
                    or not hasattr(lmk_crop, "__len__")
                    or len(lmk_crop) != 203
                ):
                    _, lmk_crop, _ = self.function_worker.run_detect_landmark(
                        swap_restorecalc,
                        bbox=_edit_bbox,
                        det_kpss=[],
                        detect_mode="203",
                        score=0.5,
                        from_points=False,
                        use_mean_eyes=use_mean_eyes,
                    )
                if (
                    lmk_crop is None
                    or not hasattr(lmk_crop, "__len__")
                    or len(lmk_crop) != 203
                ):
                    return img
                source_eye_ratio = faceutil.calc_eye_close_ratio(lmk_crop[None])
                source_lip_ratio = faceutil.calc_lip_close_ratio(lmk_crop[None])
                init_source_eye_ratio = round(float(source_eye_ratio.mean()), 2)
                init_source_lip_ratio = round(float(source_lip_ratio[0][0]), 2)

                # Prepare Image
                original_face_512, M_o2c, M_c2o = faceutil.warp_face_by_face_landmark_x(
                    img,
                    lmk_crop,
                    dsize=512,
                    scale=parameters["FaceEditorCropScaleDecimalSlider"],
                    vy_ratio=parameters["FaceEditorVYRatioDecimalSlider"],
                    interpolation=interp_mode,
                    use_mean_eyes=use_mean_eyes,
                )

                original_face_256 = t256_face(original_face_512)

                # Extract features
                x_s_info = self.function_worker.lp_motion_extractor(
                    original_face_256, parameters["FaceEditorTypeSelection"]
                )

                # --- OPTIMIZED 3D ROTATION COMPOSITION ---
                # 1. Get the original 3D rotation matrix of the target face
                R_s_original = faceutil.get_rotation_matrix(
                    x_s_info["pitch"], x_s_info["yaw"], x_s_info["roll"]
                )

                # 2. Check Python slider floats BEFORE allocating GPU tensors (avoids
                # 15 H2D tensor allocations + 11 blocking CUDA boolean syncs per face).
                device = self.models_processor.device
                head_pitch = float(parameters["HeadPitchSlider"])
                head_yaw = float(parameters["HeadYawSlider"])
                head_roll = float(parameters["HeadRollSlider"])

                if head_pitch == 0.0 and head_yaw == 0.0 and head_roll == 0.0:
                    R_d_new = R_s_original
                else:
                    delta_pitch = torch.tensor(
                        [[head_pitch]], dtype=torch.float32, device=device
                    )
                    delta_yaw = torch.tensor(
                        [[head_yaw]], dtype=torch.float32, device=device
                    )
                    delta_roll = torch.tensor(
                        [[head_roll]], dtype=torch.float32, device=device
                    )
                    # 3. Create a rotation matrix strictly for the user's manual adjustments
                    R_sliders = faceutil.get_rotation_matrix(
                        delta_pitch, delta_yaw, delta_roll
                    )
                    # 4. Compose rotations via Matrix Multiplication (R_new = R_sliders @ R_original)
                    # This completely eliminates Euler addition distortion (Gimbal Lock) on extreme angles.
                    R_d_new = R_sliders @ R_s_original

                f_s_user = self.function_worker.lp_appearance_feature_extractor(
                    original_face_256, parameters["FaceEditorTypeSelection"]
                )
                x_s_user = faceutil.transform_keypoint(x_s_info)

                # --- Extract Manual Sliders as Python floats ---
                mov_x_val = float(parameters["XAxisMovementDecimalSlider"])
                mov_y_val = float(parameters["YAxisMovementDecimalSlider"])
                mov_z_val = float(parameters["ZAxisMovementDecimalSlider"])

                eyeball_x_val = float(parameters["EyeGazeHorizontalDecimalSlider"])
                eyeball_y_val = float(parameters["EyeGazeVerticalDecimalSlider"])
                wink_val = float(parameters["EyeWinkDecimalSlider"])
                eyebrow_val = float(parameters["EyeBrowsDirectionDecimalSlider"])

                smile_val = float(parameters["MouthSmileDecimalSlider"])
                lip_var_zero_val = float(parameters["MouthPoutingDecimalSlider"])
                lip_var_one_val = float(parameters["MouthPursingDecimalSlider"])
                lip_var_two_val = float(parameters["MouthGrinDecimalSlider"])
                lip_var_three_val = float(parameters["LipsCloseOpenSlider"])

                x_c_s = x_s_info["kp"]
                delta_new = x_s_info["exp"]
                scale_new = x_s_info["scale"]
                t_new = x_s_info["t"]

                # --- Apply Modifications to Expression Delta (zero GPU syncs) ---
                if eyeball_x_val != 0.0 or eyeball_y_val != 0.0:
                    delta_new = faceutil.update_delta_new_eyeball_direction(
                        torch.tensor(eyeball_x_val, device=device),
                        torch.tensor(eyeball_y_val, device=device),
                        delta_new,
                    )
                if smile_val != 0.0:
                    delta_new = faceutil.update_delta_new_smile(
                        torch.tensor(smile_val, device=device), delta_new
                    )
                if wink_val != 0.0:
                    delta_new = faceutil.update_delta_new_wink(
                        torch.tensor(wink_val, device=device), delta_new
                    )
                if eyebrow_val != 0.0:
                    delta_new = faceutil.update_delta_new_eyebrow(
                        torch.tensor(eyebrow_val, device=device), delta_new
                    )
                if lip_var_zero_val != 0.0:
                    delta_new = faceutil.update_delta_new_lip_variation_zero(
                        torch.tensor(lip_var_zero_val, device=device), delta_new
                    )
                if lip_var_one_val != 0.0:
                    delta_new = faceutil.update_delta_new_lip_variation_one(
                        torch.tensor(lip_var_one_val, device=device), delta_new
                    )
                if lip_var_two_val != 0.0:
                    delta_new = faceutil.update_delta_new_lip_variation_two(
                        torch.tensor(lip_var_two_val, device=device), delta_new
                    )
                if lip_var_three_val != 0.0:
                    delta_new = faceutil.update_delta_new_lip_variation_three(
                        torch.tensor(lip_var_three_val, device=device), delta_new
                    )
                if mov_x_val != 0.0:
                    delta_new = faceutil.update_delta_new_mov_x(
                        torch.tensor(-mov_x_val, device=device), delta_new
                    )
                if mov_y_val != 0.0:
                    delta_new = faceutil.update_delta_new_mov_y(
                        torch.tensor(mov_y_val, device=device), delta_new
                    )

                # Calculate final driving keypoints
                x_d_new = mov_z_val * scale_new * (x_c_s @ R_d_new + delta_new) + t_new
                eyes_delta, lip_delta = None, None

                # --- Retargeting Sliders (Opening/Closing) ---
                input_eye_ratio = max(
                    min(
                        init_source_eye_ratio
                        + parameters["EyesOpenRatioDecimalSlider"],
                        0.80,
                    ),
                    0.00,
                )
                if input_eye_ratio != init_source_eye_ratio:
                    combined_eye_ratio_tensor = faceutil.calc_combined_eye_ratio(
                        [[float(input_eye_ratio)]],
                        lmk_crop,
                        device=self.models_processor.device,
                    )
                    eyes_delta = self.function_worker.lp_retarget_eye(
                        x_s_user,
                        combined_eye_ratio_tensor,
                        parameters["FaceEditorTypeSelection"],
                    )

                input_lip_ratio = max(
                    min(
                        init_source_lip_ratio
                        + parameters["LipsOpenRatioDecimalSlider"],
                        0.80,
                    ),
                    0.00,
                )
                if input_lip_ratio != init_source_lip_ratio:
                    combined_lip_ratio_tensor = faceutil.calc_combined_lip_ratio(
                        [[float(input_lip_ratio)]],
                        lmk_crop,
                        device=self.models_processor.device,
                    )
                    lip_delta = self.function_worker.lp_retarget_lip(
                        x_s_user,
                        combined_lip_ratio_tensor,
                        parameters["FaceEditorTypeSelection"],
                    )

                # Add retargeting deltas to the main motion
                x_d_new = (
                    x_d_new
                    + (eyes_delta if eyes_delta is not None else 0)
                    + (lip_delta if lip_delta is not None else 0)
                )

                # Optional Stitching
                flag_stitching_retargeting_input: bool = kwargs.get(
                    "flag_stitching_retargeting_input", True
                )
                if flag_stitching_retargeting_input:
                    x_d_new = self.function_worker.lp_stitching(
                        x_s_user, x_d_new, parameters["FaceEditorTypeSelection"]
                    )

                # Generate Image
                out = self.function_worker.lp_warp_decode(
                    f_s_user, x_s_user, x_d_new, parameters["FaceEditorTypeSelection"]
                )
                out = torch.squeeze(out)
                out = out.clamp_(0, 1)

                # --- POST-PROCESSING (Paste Back) ---
                dsize = (img.shape[1], img.shape[2])

                # 1. Create a tracking mask in crop space, inset by (2 + blur_amount)
                # and blurred BEFORE warping so Gaussian blur never bleeds outside
                # the valid warped crop into Kornia's zero-padded border (black halo).
                blur_amount = max(
                    0, int(parameters.get("FaceEditorBlurAmountSlider", 0) or 0)
                )
                h_c, w_c = int(out.shape[1]), int(out.shape[2])
                inset = min(2 + blur_amount, max(2, (min(h_c, w_c) // 2) - 2))
                warp_mask = torch.zeros(
                    (1, h_c, w_c), dtype=out.dtype, device=out.device
                )
                warp_mask[:, inset : h_c - inset, inset : w_c - inset] = 1.0
                if blur_amount > 0:
                    blur_k = blur_amount * 2 + 1
                    blur_sigma = float((blur_amount + 1) * 0.2)
                    warp_mask = v2.functional.gaussian_blur(
                        warp_mask,
                        kernel_size=[blur_k, blur_k],
                        sigma=[blur_sigma, blur_sigma],
                    ).clamp_(0.0, 1.0)
                    warp_mask[:, :2, :] = 0.0
                    warp_mask[:, -2:, :] = 0.0
                    warp_mask[:, :, :2] = 0.0
                    warp_mask[:, :, -2:] = 0.0
                warp_mask = self._apply_kornia_warp(warp_mask, M_c2o, dsize).clamp_(
                    0.0, 1.0
                )

                # 2. Warp the manipulated face back to the original frame dimensions
                out = self._apply_kornia_warp(out, M_c2o, dsize)
                out = out.mul_(255.0).clamp_(0, 255)

                # 3. Composite over the original img to preserve the background and restore input dtype
                orig_dtype = img.dtype
                img_float = img.type(torch.float32)
                img = out * warp_mask + img_float * (1.0 - warp_mask)
                if orig_dtype == torch.uint8:
                    img = torch.clamp(img, 0, 255).to(torch.uint8)
                else:
                    img = img.to(orig_dtype)

        return img

    @torch.no_grad()
    def swap_edit_face_core_makeup(
        self,
        img: torch.Tensor,
        kps: np.ndarray | None,
        parameters: dict,
        control: dict,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Applies digital makeup to the face using face parser masks.

        Args:
            img: The original image tensor.
            kps: Keypoints of the face.
            parameters: Global parameters dictionary.
            control: Control settings dictionary.

        Returns:
            torch.Tensor: Image with makeup applied.
        """
        if (
            parameters["FaceMakeupEnableToggle"]
            or parameters["HairMakeupEnableToggle"]
            or parameters["EyeBrowsMakeupEnableToggle"]
            or parameters["LipsMakeupEnableToggle"]
        ):
            if kps is not None and len(kps) >= 5:
                lmk_crop = kps
            else:
                return img

            # Use the interpolation mode passed from FrameWorker, or default to BILINEAR
            _, interp_mode = self._get_transforms()
            use_mean_eyes = control.get("LandmarkMeanEyesToggle", False)

            # Prepare Image
            original_face_512, M_o2c, M_c2o = faceutil.warp_face_by_face_landmark_x(
                img,
                lmk_crop,
                dsize=512,
                scale=parameters["FaceEditorCropScaleDecimalSlider"],
                vy_ratio=parameters["FaceEditorVYRatioDecimalSlider"],
                interpolation=interp_mode,
                use_mean_eyes=use_mean_eyes,
            )

            # 1. The call generates both the makeup image AND the exact mask from FaceParser
            out, mask_out = self.function_worker.apply_face_makeup(
                original_face_512, parameters
            )

            # 2. Failsafe: Ensure the output tensor remains exactly 512x512
            if out.shape[-1] != 512:
                out = v2.Resize((512, 512), antialias=True)(out)

            # 3. Quality & Safety Fix: We use the TRUE makeup mask (mask_out)
            # instead of the generic LivePortrait square mask to preserve original skin quality.
            if mask_out is None:
                mask_out = torch.ones(
                    (1, 512, 512), dtype=torch.float32, device=out.device
                )
            elif mask_out.shape[-1] != 512:
                mask_out = v2.Resize((512, 512), antialias=True)(mask_out)

            # 4. Soften the image and blur the mask edges for smooth blending
            out = torch.clamp(torch.div(out, 255.0), 0, 1).type(torch.float32)
            gauss = v2.GaussianBlur(kernel_size=5 * 2 + 1, sigma=(5 + 1) * 0.2)
            mask_crop = gauss(mask_out)
            # Zero outer 2px border so warped crop edges never leave rectangular seams
            mask_crop[..., :2, :] = 0.0
            mask_crop[..., -2:, :] = 0.0
            mask_crop[..., :, :2] = 0.0
            mask_crop[..., :, -2:] = 0.0

            # 5. Final pasting: Only the makeup pixels are pasted, keeping the original skin intact
            img = faceutil.paste_back_adv(
                out,
                M_c2o,
                img,
                mask_crop,
                crop_range="0_1",
                img_range="0_255",
            )

        return img

    @torch.no_grad()
    def apply_face_shaping_gpu(
        self, img: torch.Tensor, kps: np.ndarray, parameters: dict
    ) -> torch.Tensor:
        """
        Pure PyTorch implementation of 2D Mesh Deformation for Face Shaping.
        Uses F.grid_sample to warp the tensor based on morphological coordinate offsets.
        Runs entirely on the GPU to prevent host-to-device bottlenecks.

        Handles both torch.uint8 (pre-swap original canvas) and torch.float32 (post-swap)
        safely on CUDA devices.

        Args:
            img: 512x512 aligned swap tensor [C, H, W]
            kps: 5-point landmarks in the 512x512 space
            parameters: Dictionary containing the slider values

        Returns:
            torch.Tensor: Warped face tensor preserving the original input dtype.
        """
        if not parameters.get("FaceShapingEnableToggle", False):
            return img
        if kps is None or len(kps) < 5 or not np.all(np.isfinite(kps[:5])):
            return img
        eye_dist = float(np.linalg.norm(kps[0] - kps[1]))
        if not np.isfinite(eye_dist) or eye_dist <= 1e-6:
            return img

        device = img.device
        C, H, W = img.shape

        # 1. Thread-safe, device-keyed Coordinate Grid Caching (bounded LRU-8)
        cache_key = (H, W, str(device))
        with self._shaping_cache_lock:
            cache_entry = self._shaping_cache.get(cache_key)
            if cache_entry is not None:
                self._shaping_cache.move_to_end(cache_key)
            else:
                y, x = torch.meshgrid(
                    torch.arange(H, device=device, dtype=torch.float32),
                    torch.arange(W, device=device, dtype=torch.float32),
                    indexing="ij",
                )

                face_center_x = float(W / 2.0)
                face_center_y = float(H / 2.0)

                # Static distances from center
                x_diff = x - face_center_x
                y_diff = y - face_center_y

                # Edge Falloff Mask: Pre-computed 10% bounding box margin.
                # Protects the 512x512 borders for a seamless paste-back while freeing the forehead/chin.
                margin_x = float(W * 0.10)
                margin_y = float(H * 0.10)
                x_dist = torch.min(x, W - 1.0 - x) / margin_x
                y_dist = torch.min(y, H - 1.0 - y) / margin_y
                edge_mask = torch.clamp(x_dist, 0.0, 1.0) * torch.clamp(
                    y_dist, 0.0, 1.0
                )
                edge_mask = (
                    edge_mask * edge_mask * (3.0 - 2.0 * edge_mask)
                )  # Smoothstep

                cache_entry = {
                    "shape": (H, W),
                    "x": x,
                    "y": y,
                    "x_diff": x_diff,
                    "y_diff": y_diff,
                    "edge_mask": edge_mask,
                }
                if len(self._shaping_cache) >= getattr(
                    self, "_shaping_cache_max_size", 8
                ):
                    self._shaping_cache.popitem(last=False)
                self._shaping_cache[cache_key] = cache_entry

        # Initialize mutable maps and static references
        static_x = cache_entry["x"]
        static_y = cache_entry["y"]
        x_diff = cache_entry["x_diff"]
        y_diff = cache_entry["y_diff"]
        edge_mask = cache_entry["edge_mask"]

        map_x = static_x.clone()
        map_y = static_y.clone()

        # 2. Dynamic Feature Coordinates (Derived from 5-point ArcFace Canonical KPS)
        eyes_y = float((kps[0, 1] + kps[1, 1]) / 2.0)
        nose_y = float(kps[2, 1])
        mouth_y = float((kps[3, 1] + kps[4, 1]) / 2.0)

        face_width = eye_dist * 2.5
        face_height = face_width * 1.3

        # 3. Feature Protection Masks (Uses static_y to prevent masking interference)
        eyes_prot_range = face_height * 0.12
        nose_prot_range = face_height * 0.15
        mouth_prot_range = face_height * 0.12

        eyes_mask = torch.exp(-((static_y - eyes_y) ** 2) / (2 * eyes_prot_range**2))
        nose_mask = torch.exp(-((static_y - nose_y) ** 2) / (2 * nose_prot_range**2))
        mouth_mask = torch.exp(-((static_y - mouth_y) ** 2) / (2 * mouth_prot_range**2))

        features_x_range = face_width * 0.25
        features_x_mask = torch.exp(-(x_diff**2) / (2 * features_x_range**2))
        features_protection = (eyes_mask + nose_mask + mouth_mask) * features_x_mask

        deformation_mask = 1.0 - torch.clamp(features_protection, 0.0, 1.0)
        final_mask = deformation_mask * edge_mask

        # 4. Deformation Morphologies
        # Note: Slider < 50 (Shrink) yields negative power. Slider > 50 (Enlarge) yields positive power.
        # map_coord -= diff * power correctly maps the F.grid_sample destination space for both.

        # Face Slimming (Targets upper cheeks)
        val_face_slim = float(parameters.get("FaceShapingFaceSlimSlider", 50))
        if abs(val_face_slim - 50.0) > 1:
            slim_power = ((val_face_slim - 50.0) / 50.0) * 0.4
            vertical_range = face_height * 0.35
            y_weight = torch.exp(-((static_y - nose_y) ** 2) / (2 * vertical_range**2))
            optimal_dist = face_width * 0.35
            x_weight = torch.exp(
                -((torch.abs(x_diff) - optimal_dist) ** 2)
                / (2 * (face_width * 0.15) ** 2)
            )
            map_x -= x_diff * slim_power * (y_weight * x_weight * final_mask)

        # Chin Slimming (Targets lower jaw contour)
        val_chin_slim = float(parameters.get("FaceShapingChinSlimSlider", 50))
        if abs(val_chin_slim - 50.0) > 1:
            chin_power = ((val_chin_slim - 50.0) / 50.0) * 0.5
            cheek_center_y = mouth_y + mouth_prot_range * 0.5
            vertical_range = face_height * 0.25
            optimal_dist = face_width * 0.25
            y_weight = torch.exp(
                -((static_y - cheek_center_y) ** 2) / (2 * vertical_range**2)
            )
            x_weight = torch.exp(
                -((torch.abs(x_diff) - optimal_dist) ** 2)
                / (2 * (face_width * 0.12) ** 2)
            )
            map_x -= x_diff * chin_power * (y_weight * x_weight * final_mask)

        # Forehead Height
        val_forehead = float(parameters.get("FaceShapingForeheadSlider", 50))
        if abs(val_forehead - 50.0) > 1:
            forehead_power = ((val_forehead - 50.0) / 50.0) * 0.4
            forehead_end = eyes_y - eyes_prot_range
            y_ratio = (forehead_end - static_y) / max(forehead_end, 1.0)
            y_gradient = torch.clamp(y_ratio, 0.0, 1.0)
            y_gradient = y_gradient * y_gradient * (3.0 - 2.0 * y_gradient)
            x_weight = torch.exp(-(x_diff**2) / (2 * (face_width * 0.45) ** 2))
            forehead_mask = (
                (static_y < forehead_end).float() * y_gradient * x_weight * final_mask
            )
            max_deform = face_height * 0.2
            map_y -= torch.clamp(
                y_diff * forehead_power * forehead_mask, -max_deform, max_deform
            )

        # Chin Length
        val_chin_length = float(parameters.get("FaceShapingChinLengthSlider", 50))
        if abs(val_chin_length - 50.0) > 1:
            length_power = ((val_chin_length - 50.0) / 50.0) * 0.3
            chin_start = mouth_y + mouth_prot_range
            chin_region = (static_y > chin_start).float()
            y_ratio = (static_y - chin_start) / max(H - chin_start, 1.0)
            y_gradient = torch.clamp(y_ratio, 0.0, 1.0)
            y_gradient = y_gradient * y_gradient * (3.0 - 2.0 * y_gradient)
            x_weight = torch.exp(-(x_diff**2) / (2 * (face_width * 0.4) ** 2))
            chin_mask = (
                chin_region * y_gradient * x_weight * final_mask * (1.0 - mouth_mask)
            )
            max_deform = face_height * 0.15
            map_y -= torch.clamp(
                y_diff * length_power * chin_mask, -max_deform, max_deform
            )

        # Face Length
        val_face_length = float(parameters.get("FaceShapingFaceLengthSlider", 50))
        if abs(val_face_length - 50.0) > 1:
            length_power = ((val_face_length - 50.0) / 50.0) * 0.3
            top_area = (static_y < (eyes_y - eyes_prot_range)).float()
            bottom_area = (static_y > (mouth_y + mouth_prot_range)).float()

            top_ratio = (eyes_y - eyes_prot_range - static_y) / max(eyes_y, 1.0)
            top_mask = top_area * torch.clamp(top_ratio, 0.0, 1.0) * final_mask

            bottom_ratio = (static_y - (mouth_y + mouth_prot_range)) / max(
                H - mouth_y, 1.0
            )
            bottom_mask = bottom_area * torch.clamp(bottom_ratio, 0.0, 1.0) * final_mask

            x_weight = torch.exp(-(x_diff**2) / (2 * (face_width * 0.4) ** 2))
            y_offset = y_diff * length_power * x_weight * (top_mask + bottom_mask)
            map_y -= torch.clamp(y_offset, -face_height * 0.15, face_height * 0.15)

        # 5. Normalize Coordinates for F.grid_sample (-1.0 to 1.0)
        grid_x_norm = (map_x / (W - 1)) * 2.0 - 1.0
        grid_y_norm = (map_y / (H - 1)) * 2.0 - 1.0

        # Combine into expected [1, H, W, 2] shape
        grid = torch.stack((grid_x_norm, grid_y_norm), dim=-1).unsqueeze(0)

        # 6. Apply Warp natively on GPU with strict dtype protection
        import torch.nn.functional as F

        orig_dtype = img.dtype
        is_byte = orig_dtype == torch.uint8
        work_img = img.float() if orig_dtype != torch.float32 else img

        img_warped = F.grid_sample(
            work_img.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=True,
        ).squeeze(0)

        if is_byte:
            img_warped = img_warped.clamp(0.0, 255.0).round().to(torch.uint8)
        elif orig_dtype != torch.float32:
            img_warped = img_warped.to(orig_dtype)

        return img_warped
