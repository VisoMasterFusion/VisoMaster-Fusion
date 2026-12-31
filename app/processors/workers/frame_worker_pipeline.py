import math
import threading
from collections import OrderedDict
from math import ceil
from typing import TYPE_CHECKING, Any, cast

import kornia.color as kc
import kornia.enhance as ke
import kornia.geometry.transform as kgm
import numpy as np
import skimage.transform as trans
import torch
import torch.nn.functional as F
from torchvision.transforms import v2

from app.processors.step_times import phase, timed
from app.processors.utils import faceutil

if TYPE_CHECKING:
    # Forward reference to the main FrameWorker orchestrator
    from .frame_worker import FrameWorker


def _compute_face_oval_frame(
    kps_crop: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Compute center, oriented axes, scale, and oval radii from 5-pt crop landmarks.

    Returns ``(cx, cy, right_x, right_y, down_x, down_y, face_scale, rx, ry)``.
    Uses eye-to-mouth height and inter-ocular width so scale remains stable across
    both frontal and extreme side-profile poses.
    """
    eye_mid = 0.5 * (kps_crop[0] + kps_crop[1])
    mouth_mid = 0.5 * (kps_crop[3] + kps_crop[4])
    # Center sits slightly below the eyes (~38% toward the mouth) so the oval
    # matches forehead-to-chin and cheek-to-cheek anatomy in ArcFace space.
    cx = float(0.62 * eye_mid[0] + 0.38 * mouth_mid[0])
    cy = float(0.62 * eye_mid[1] + 0.38 * mouth_mid[1])

    down_vec_x = float(mouth_mid[0] - eye_mid[0])
    down_vec_y = float(mouth_mid[1] - eye_mid[1])
    eye_mouth_dist = float(math.hypot(down_vec_x, down_vec_y))

    eye_vec_x = float(kps_crop[1, 0] - kps_crop[0, 0])
    eye_vec_y = float(kps_crop[1, 1] - kps_crop[0, 1])
    eye_dist = float(math.hypot(eye_vec_x, eye_vec_y))

    if eye_mouth_dist >= 1e-3:
        down_x = down_vec_x / eye_mouth_dist
        down_y = down_vec_y / eye_mouth_dist
        right_x = down_y
        right_y = -down_x
    elif eye_dist >= 1e-3:
        right_x = eye_vec_x / eye_dist
        right_y = eye_vec_y / eye_dist
        down_x = -right_y
        down_y = right_x
    else:
        right_x, right_y = 1.0, 0.0
        down_x, down_y = 0.0, 1.0

    face_scale = max(eye_mouth_dist, eye_dist, 15.0)
    rx = 0.85 * face_scale
    ry = 1.05 * face_scale
    return cx, cy, right_x, right_y, down_x, down_y, face_scale, rx, ry


def build_neighbor_face_exclusion_mask(
    own_kps5: np.ndarray,
    neighbor_kps5_list: list[np.ndarray],
    similarity_tform: Any,
    mask_size: int = 512,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build a smooth [1, mask_size, mask_size] shield blocking mask bleed onto adjacent faces.

    Projects ``own_kps5`` and each neighbor's 5-point landmarks into the aligned
    512x512 crop space via ``similarity_tform``. For every neighbor whose face
    oval reaches inside the crop:
    - Gates exclusion strictly to the neighbor's oriented face oval (no infinite
      half-plane slicing diagonally across empty space or own forehead).
    - Splits equal-depth contact zones using scale-normalized oval distance so
      larger faces are never carved in half by an unweighted 50/50 midpoint.
    - Respects foreground/background depth inferred from relative face scale:
      a clearly larger foreground face keeps its full face oval intact while
      still preventing bleed onto a smaller background face peeking out behind it,
      and a smaller background face cleanly yields to a larger foreground face.
    """
    shield = torch.ones((1, mask_size, mask_size), dtype=torch.float32, device=device)
    if not neighbor_kps5_list or own_kps5 is None or similarity_tform is None:
        return shield

    own_arr = np.asarray(own_kps5, dtype=np.float32)
    if own_arr.shape != (5, 2) or not np.all(np.isfinite(own_arr)):
        return shield

    own_crop = np.asarray(similarity_tform(own_arr), dtype=np.float32)
    if not np.all(np.isfinite(own_crop)):
        return shield

    yy = torch.arange(mask_size, device=device, dtype=torch.float32).view(
        1, mask_size, 1
    )
    xx = torch.arange(mask_size, device=device, dtype=torch.float32).view(
        1, 1, mask_size
    )

    (
        own_cx,
        own_cy,
        own_rx_x,
        own_rx_y,
        own_dx,
        own_dy,
        own_scale,
        own_rx,
        own_ry,
    ) = _compute_face_oval_frame(own_crop)
    own_rel_x = xx - own_cx
    own_rel_y = yy - own_cy
    own_u = (own_rel_x * own_rx_x + own_rel_y * own_rx_y) / own_rx
    own_v = (own_rel_x * own_dx + own_rel_y * own_dy) / own_ry
    own_oval_dist = torch.sqrt(own_u * own_u + own_v * own_v + 1e-6)

    for nb_raw in neighbor_kps5_list:
        if nb_raw is None:
            continue
        nb_arr = np.asarray(nb_raw, dtype=np.float32)
        if nb_arr.shape != (5, 2) or not np.all(np.isfinite(nb_arr)):
            continue
        nb_crop = np.asarray(similarity_tform(nb_arr), dtype=np.float32)
        if not np.all(np.isfinite(nb_crop)):
            continue

        nb_cx, nb_cy, nb_rx_x, nb_rx_y, nb_dx, nb_dy, nb_scale, nb_rx, nb_ry = (
            _compute_face_oval_frame(nb_crop)
        )

        # Skip neighbors whose face oval cannot reach inside this crop
        nb_reach = 1.25 * max(nb_rx, nb_ry)
        if (
            nb_cx < -nb_reach
            or nb_cx > (mask_size + nb_reach)
            or nb_cy < -nb_reach
            or nb_cy > (mask_size + nb_reach)
        ):
            continue

        center_dist = float(math.hypot(nb_cx - own_cx, nb_cy - own_cy))
        if center_dist < 12.0:
            continue

        nb_rel_x = xx - nb_cx
        nb_rel_y = yy - nb_cy
        nb_u = (nb_rel_x * nb_rx_x + nb_rel_y * nb_rx_y) / nb_rx
        nb_v = (nb_rel_x * nb_dx + nb_rel_y * nb_dy) / nb_ry
        nb_oval_dist = torch.sqrt(nb_u * nb_u + nb_v * nb_v + 1e-6)

        # 1. Locality gate: exclude only inside/bordering the neighbor's actual face oval
        inside_neighbor_oval = torch.clamp((1.12 - nb_oval_dist) / 0.22, 0.0, 1.0)

        # 2. Scale-normalized ownership split (slightly favors own face at exact seam)
        neighbor_closer = torch.clamp(
            ((own_oval_dist - nb_oval_dist) - 0.04) / 0.22 + 0.5, 0.0, 1.0
        )

        # 3. Foreground/background depth priority inferred from relative face scale
        size_ratio = own_scale / max(nb_scale, 1e-3)
        own_is_foreground = max(0.0, min(1.0, (size_ratio - 1.10) / 0.30))
        neighbor_is_foreground = max(
            0.0, min(1.0, ((1.0 / max(size_ratio, 1e-3)) - 1.10) / 0.30)
        )

        if neighbor_is_foreground > 0.0:
            neighbor_ownership = neighbor_closer + neighbor_is_foreground * (
                1.0 - neighbor_closer
            )
        else:
            neighbor_ownership = neighbor_closer

        if own_is_foreground > 0.0:
            # Protect foreground own face out to its full cheek/jaw contour
            own_face_protect = torch.clamp((1.18 - own_oval_dist) / 0.18, 0.0, 1.0)
            neighbor_ownership = neighbor_ownership * (
                1.0 - own_is_foreground * own_face_protect
            )

        exclude_weight = inside_neighbor_oval * neighbor_ownership
        shield = shield * (1.0 - exclude_weight)

    return shield


def ensure_target_face_kv_map(
    worker: Any, target_face: Any, control: dict[str, Any]
) -> None:
    """Lazily promote or rebuild ``target_face.assigned_kv_map`` when denoiser is ON.

    Supports both raw ``assigned_input_faces`` and ``assigned_merged_embeddings``,
    tracks ``AverageKVToggle`` mismatches across marker transitions, acquires
    ``denoiser_kv_extraction_lock`` in canonical lock order, and skips per-frame
    retries when assigned sources are known to contain no K/V data.
    """
    if target_face is None:
        return
    denoiser_on = (
        control.get("DenoiserUNetEnableBeforeRestorersToggle", False)
        or control.get("DenoiserAfterFirstRestorerToggle", False)
        or control.get("DenoiserAfterRestorersToggle", False)
    )
    if not denoiser_on:
        return

    desired_avg_mode = bool(control.get("AverageKVToggle", False))
    desired_token_merge = bool(control.get("KVTokenMergeToggle", True))
    desired_token_merge_budget = max(
        1, int(control.get("KVTokenMergeMaxSourcesSlider", 4))
    )
    desired_kv_sig = (
        desired_avg_mode,
        desired_token_merge,
        desired_token_merge_budget,
    )

    def _needs_promotion() -> bool:
        current_kv = getattr(target_face, "assigned_kv_map", None)
        kv_state = getattr(target_face, "_kv_state", None)
        if isinstance(kv_state, tuple) and len(kv_state) == 2:
            existing_kv, existing_avg_mode = kv_state
        else:
            existing_kv = current_kv
            existing_avg_mode = getattr(target_face, "_assigned_kv_average_mode", None)
        if current_kv is None or existing_kv is None:
            return True
        existing_merge_sig = getattr(target_face, "_assigned_kv_merge_sig", None)
        if existing_merge_sig is not None:
            return existing_merge_sig != desired_kv_sig
        if existing_avg_mode is None:
            return False
        # Legacy state without _assigned_kv_merge_sig: rebuild if AverageKVToggle
        # changed or if token merging is explicitly requested while AverageKVToggle is OFF.
        return existing_avg_mode != desired_avg_mode or (
            (not desired_avg_mode) and bool(control.get("KVTokenMergeToggle", False))
        )

    if not _needs_promotion():
        return

    assigned_inputs = getattr(target_face, "assigned_input_faces", None) or {}
    assigned_embeds = getattr(target_face, "assigned_merged_embeddings", None) or {}
    if not assigned_inputs and not assigned_embeds:
        return

    try:
        input_keys = tuple(assigned_inputs.keys())
        embed_keys = tuple(assigned_embeds.keys())
    except RuntimeError:
        # Concurrent GUI dict mutation; skip O(1) absent fast-path and let lock path run
        input_keys = ()
        embed_keys = ()
    absent_sig = (input_keys, embed_keys) if (input_keys or embed_keys) else None
    if (
        absent_sig is not None
        and getattr(target_face, "_kv_absent_sig", None) == absent_sig
    ):
        return

    # O(1) guard against per-frame retry loops when assigned sources are known
    # to have no K/V data (legacy embeddings without K/V, or failed input extraction).
    mw = getattr(target_face, "main_window", None) or getattr(
        worker, "main_window", None
    )
    if mw is not None:
        all_embeds: dict[Any, Any] = {}
        merged_map = getattr(mw, "merged_embeddings", None)
        if isinstance(merged_map, dict):
            all_embeds.update(merged_map)
        tab_states = getattr(mw, "embedding_tab_states", None)
        if isinstance(tab_states, list):
            for state in tab_states:
                if isinstance(state, dict) and isinstance(
                    state.get("embeddings"), dict
                ):
                    all_embeds.update(state["embeddings"])

        matched_embed_btns = [
            all_embeds[eid] for eid in assigned_embeds if eid in all_embeds
        ]
        has_embed_kv = any(
            bool(getattr(btn, "kv_map_list", None))
            or bool(getattr(btn, "kv_map", None))
            for btn in matched_embed_btns
        )
        if not assigned_inputs and matched_embed_btns and not has_embed_kv:
            if absent_sig is not None:
                target_face._kv_absent_sig = absent_sig
            return

        if assigned_inputs and not has_embed_kv:
            input_faces_map = getattr(mw, "input_faces", None)
            if isinstance(input_faces_map, dict):
                matched_input_btns = [
                    input_faces_map[iid] for iid in input_keys if iid in input_faces_map
                ]
                if (
                    matched_input_btns
                    and all(
                        getattr(btn, "kv_map", None) == {} for btn in matched_input_btns
                    )
                    and (
                        not assigned_embeds or (matched_embed_btns and not has_embed_kv)
                    )
                ):
                    if absent_sig is not None:
                        target_face._kv_absent_sig = absent_sig
                    return

    _kv_lock = getattr(
        getattr(worker, "function_worker", None), "denoiser_kv_extraction_lock", None
    ) or getattr(getattr(worker, "models_processor", None), "model_lock", None)

    def _run_calc() -> None:
        if not _needs_promotion():
            return
        calc_fn = getattr(target_face, "calculate_assigned_input_embedding", None)
        if callable(calc_fn):
            try:
                calc_fn(control_override=control)
            except TypeError:
                calc_fn()

    if _kv_lock is not None:
        with _kv_lock:
            _run_calc()
    else:
        _run_calc()


class PipelineProcessor:
    """
    Handles the heavy tensor operations, model inference, and VRAM management.
    Operates strictly within the CUDA stream and thread context of its parent FrameWorker.
    """

    _MOUTH_STATE_LOCK = threading.Lock()

    def __init__(self, worker: "FrameWorker"):
        self.worker = worker

        # FW-MEM-01: Gabor kernel cache as strictly typed LRU-bounded OrderedDict
        self._gabor_kernels_expanded_cache: OrderedDict[tuple, torch.Tensor] = (
            OrderedDict()
        )
        self._gabor_kernels_cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()

        # Per-worker snapshot of Left-eye AutoColor masked stats so VR stereo Right eye
        # matches the exact same frame's color tone without cross-frame temporal lag.
        self._vr_last_color_stats_ema: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}

        # LRU cache for deterministic 128x128 border masks keyed by slider values + device
        self._border_mask_cache: OrderedDict[
            tuple, tuple[torch.Tensor, torch.Tensor]
        ] = OrderedDict()

        # OPTIMIZATION: Cached Convolution Kernels (VRAM)
        self._kernel_lap: torch.Tensor | None = None
        self._kernel_sobel_x: torch.Tensor | None = None
        self._kernel_sobel_y: torch.Tensor | None = None
        self._kernel_lap_sobel: torch.Tensor | None = None

        self._mouth_action_score: float = 0.0

    @property
    def kernel_lap(self) -> torch.Tensor:
        """Lazy initialization of the Laplacian kernel to ensure Thread-Safe CUDA allocation."""
        if self._kernel_lap is None:
            device = self.worker.models_processor.device
            self._kernel_lap = torch.tensor(
                [[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=device, dtype=torch.float32
            ).view(1, 1, 3, 3)
        return self._kernel_lap

    @property
    def kernel_sobel_x(self) -> torch.Tensor:
        """Lazy initialization of the Sobel X kernel to ensure Thread-Safe CUDA allocation."""
        if self._kernel_sobel_x is None:
            device = self.worker.models_processor.device
            self._kernel_sobel_x = torch.tensor(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=torch.float32
            ).view(1, 1, 3, 3)
        return self._kernel_sobel_x

    @property
    def kernel_sobel_y(self) -> torch.Tensor:
        """Lazy initialization of the Sobel Y kernel to ensure Thread-Safe CUDA allocation."""
        if self._kernel_sobel_y is None:
            self._kernel_sobel_y = self.kernel_sobel_x.transpose(2, 3)
        return self._kernel_sobel_y

    @property
    def kernel_lap_sobel(self) -> torch.Tensor:
        """Fused [3, 1, 3, 3] filter bank: [Laplacian, Sobel-X, Sobel-Y]."""
        if self._kernel_lap_sobel is None:
            self._kernel_lap_sobel = torch.cat(
                [self.kernel_lap, self.kernel_sobel_x, self.kernel_sobel_y], dim=0
            ).contiguous()
        return self._kernel_lap_sobel

    @timed("Denoiser")
    def _apply_denoiser_pass(
        self,
        image_tensor_cxhxw_uint8: torch.Tensor,
        control: dict[str, Any],
        pass_suffix: str,
        kv_map: dict | None,
        color_mask: torch.Tensor | None = None,
        blend_mask: torch.Tensor | None = None,
        blend_dst: np.ndarray | None = None,
        fallback_blend_dst: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Helper to run the diffusion-based denoiser (Ref-LDM).

        FW-QUAL-13: pass_suffix convention:
          - "Before"     → DenoiserUNetEnableBeforeRestorersToggle (before Restoration 1)
          - "AfterFirst" → DenoiserAfterFirstRestorerToggle (between Restoration 1 and 2)
          - "After"      → DenoiserAfterRestorersToggle (after Restoration 2)
        """
        use_exclusive_path = control.get("UseReferenceExclusivePathToggle", True)
        denoiser_seed_from_slider_val = int(control.get("DenoiserBaseSeedSlider", 1))
        denoiser_mode_val = control.get(
            f"DenoiserModeSelection{pass_suffix}", "Single Step (Fast)"
        )
        ddim_steps_val = int(control.get(f"DenoiserDDIMStepsSlider{pass_suffix}", 20))
        full_restore_t_start_val = int(
            control.get(f"DenoiserFullRestoreStartTimestepSlider{pass_suffix}", 900)
        )
        denoiser_schedule_val = str(
            control.get(f"DenoiserScheduleSelection{pass_suffix}", "Default")
        )
        cfg_scale_val = float(
            control.get(f"DenoiserCFGScaleDecimalSlider{pass_suffix}", 1.0)
        )
        single_step_t_val = int(
            control.get(f"DenoiserSingleStepTimestepSlider{pass_suffix}", 1)
        )
        sharpen_val = float(
            control.get(f"DenoiserLatentSharpeningDecimalSlider{pass_suffix}", 0.0)
        )

        # Global Color Correction toggle (applied equally to all active passes)
        enable_color = control.get("DenoiserColorCorrectionToggle", True)

        # Coarse grain mitigation and micro-grain synthesis controls
        coarse_grain_reduction_val: float = (
            float(control.get("DenoiserCoarseGrainAmountDecimalSlider", 0.50))
            if control.get("DenoiserCoarseGrainReductionToggle", False)
            else 0.0
        )
        micro_grain_val: float = (
            float(control.get("DenoiserMicroGrainStrengthDecimalSlider", 0.15))
            if control.get("DenoiserMicroGrainToggle", False)
            else 0.0
        )

        limited_cfg_enabled_val: bool = bool(
            control.get("DenoiserLimitedCFGToggle", False)
        )
        cfg_interval_end_val: float = float(
            control.get("DenoiserCFGIntervalEndDecimalSlider", 0.60)
        )

        if not kv_map and use_exclusive_path:
            return image_tensor_cxhxw_uint8

        effective_blend_dst: np.ndarray | None = None
        if blend_dst is not None or fallback_blend_dst is not None:
            ffhq_kps = getattr(self.worker.models_processor, "FFHQ_kps", None)
            if ffhq_kps is None:
                from app.processors.models_data import FFHQ_KPS

                ffhq_kps = FFHQ_KPS
            for cand_dst in (blend_dst, fallback_blend_dst):
                if (
                    cand_dst is not None
                    and faceutil.estimate_safe_ffhq_similarity(cand_dst, ffhq_kps)
                    is not None
                ):
                    effective_blend_dst = cand_dst
                    break

        try:
            denoised_image = self.worker.function_worker.apply_denoiser_unet(
                image_tensor_cxhxw_uint8,
                reference_kv_map=kv_map,
                use_reference_exclusive_path=use_exclusive_path,
                denoiser_mode=denoiser_mode_val,
                base_seed=denoiser_seed_from_slider_val,
                denoiser_single_step_t=single_step_t_val,
                denoiser_ddim_steps=ddim_steps_val,
                denoiser_cfg_scale=cfg_scale_val,
                latent_sharpening_strength=sharpen_val,
                enable_color_correction=enable_color,
                color_mask=color_mask,
                coarse_grain_reduction=coarse_grain_reduction_val,
                micro_grain_strength=micro_grain_val,
                limited_cfg_enabled=limited_cfg_enabled_val,
                cfg_interval_end=cfg_interval_end_val,
                blend_dst=effective_blend_dst,
                denoiser_full_restore_t_start=full_restore_t_start_val,
                denoiser_schedule=denoiser_schedule_val,
            )
        except TypeError as exc:
            err_msg = str(exc)
            if (
                "denoiser_full_restore_t_start" not in err_msg
                and "denoiser_schedule" not in err_msg
            ):
                raise
            denoised_image = self.worker.function_worker.apply_denoiser_unet(
                image_tensor_cxhxw_uint8,
                reference_kv_map=kv_map,
                use_reference_exclusive_path=use_exclusive_path,
                denoiser_mode=denoiser_mode_val,
                base_seed=denoiser_seed_from_slider_val,
                denoiser_single_step_t=single_step_t_val,
                denoiser_ddim_steps=ddim_steps_val,
                denoiser_cfg_scale=cfg_scale_val,
                latent_sharpening_strength=sharpen_val,
                enable_color_correction=enable_color,
                color_mask=color_mask,
                coarse_grain_reduction=coarse_grain_reduction_val,
                micro_grain_strength=micro_grain_val,
                limited_cfg_enabled=limited_cfg_enabled_val,
                cfg_interval_end=cfg_interval_end_val,
                blend_dst=effective_blend_dst,
            )

        denoised_image = torch.clamp(denoised_image, 0, 255)

        # Restrict Denoiser to the active Swap Mask.
        if blend_mask is not None:
            if (
                blend_mask.shape[-1] != denoised_image.shape[-1]
                or blend_mask.shape[-2] != denoised_image.shape[-2]
            ):
                blend_mask = v2.functional.resize(
                    blend_mask,
                    [denoised_image.shape[-2], denoised_image.shape[-1]],
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=False,
                )

            denoised_image = torch.lerp(
                image_tensor_cxhxw_uint8.float(), denoised_image.float(), blend_mask
            ).to(image_tensor_cxhxw_uint8.dtype)

        return denoised_image

    @staticmethod
    @torch.no_grad()
    def _apply_likeness(
        source_latent: torch.Tensor, target_latent: torch.Tensor, params: dict
    ) -> torch.Tensor:
        """FW-QUAL-09: Identity Boost (Face Likeness) via SLERP / LERP on ArcFace embeddings.
        Now includes Latent Overdrive (Magnitude Scaling) via FaceLikenessStrengthDecimalSlider
        to increase identity strength without geometric warping.
        """
        if not params.get("FaceLikenessEnableToggle", False):
            return source_latent

        factor: float = float(params.get("FaceLikenessFactorDecimalSlider", 0.0))

        # Extract the new volume multiplier. Default to 1.0 (baseline energy) if missing.
        strength_multiplier: float = float(
            params.get("FaceLikenessStrengthDecimalSlider", 1.0)
        )

        # Early return only if both sliders are at their passive baseline
        if factor == 0.0 and strength_multiplier == 1.0:
            return source_latent

        # 1. Capture original energy (Norms are generally constant in ArcFace)
        s_norm: torch.Tensor = torch.norm(source_latent)
        t_norm: torch.Tensor = torch.norm(target_latent)

        if s_norm < 1e-6 or t_norm < 1e-6:
            return source_latent

        # 2. Normalize to get directional vectors on the hypersphere
        s_dir: torch.Tensor = source_latent / s_norm
        t_dir: torch.Tensor = target_latent / t_norm

        # Declare the variable once for mypy inference
        blended_dir: torch.Tensor

        if factor < 0.0:
            # --- INTERPOLATION (SLERP) ---
            # Move naturally towards the target face along the sphere
            t: float = 1.0 + factor

            cos_theta: torch.Tensor = torch.sum(s_dir * t_dir)
            cos_theta = torch.clamp(cos_theta, -0.9999, 0.9999)
            theta: torch.Tensor = torch.acos(cos_theta)
            sin_theta: torch.Tensor = torch.sin(theta)

            if sin_theta < 1e-3:
                # Removed redundant type hint here
                blended_dir = (1.0 - t) * t_dir + t * s_dir
            else:
                weight_t: torch.Tensor = torch.sin((1.0 - t) * theta) / sin_theta
                weight_s: torch.Tensor = torch.sin(t * theta) / sin_theta
                # Removed redundant type hint here
                blended_dir = weight_t * t_dir + weight_s * s_dir

        elif factor > 0.0:
            # --- EXTRAPOLATION (LERP) ---
            # Push the vector away from the target to exaggerate the source identity
            difference_vector: torch.Tensor = s_dir - t_dir
            # Removed redundant type hint here
            blended_dir = s_dir + (factor * difference_vector)

        else:
            # Factor is 0.0, but strength_multiplier is active. Keep original direction.
            # Removed redundant type hint here
            blended_dir = s_dir

        # 3. Apply Directional Normalization and Latent Overdrive (Volume)
        blended_dir = blended_dir / torch.norm(blended_dir).clamp_min(1e-8)

        # Multiply the original source energy by the new slider's volume
        final_latent: torch.Tensor = blended_dir * (s_norm * strength_multiplier)

        return final_latent

    def get_affined_face_dim_and_swapping_latents(
        self,
        original_faces: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        swapper_model: str,
        dfm_model_name: str | None,
        s_e: np.ndarray | None,
        t_e: np.ndarray | None,
        parameters: dict[str, Any],
        cmddebug: bool,
        tform: Any,
    ) -> tuple[torch.Tensor | None, Any | None, int, torch.Tensor | list | None]:
        """
        Selects the correct input face resolution and computes the swapping latent vector
        for the active swapper model.

        Args:
            original_faces: Tuple ``(face_512, face_384, face_256, face_128)`` of CHW tensors.
            swapper_model:  Active swapper name (e.g. ``"Inswapper128"``).
            dfm_model_name: DFM model filename; used only when swapper_model is ``"DeepFaceLive (DFM)"``.
            s_e:            Source ArcFace embedding (numpy array) or ``None`` for DFM.
            t_e:            Target ArcFace embedding (numpy array) or ``None``.
            parameters:     Per-face parameter dict.
            cmddebug:       Whether command-line debug output is enabled.
            tform:          Similarity transform (used by Inswapper auto-resolution).

        Returns:
            Tuple ``(input_face_affined, dfm_model_instance, dim, latent)`` where
            *input_face_affined* is ``None`` on failure, *dim* is the resolution multiplier
            (1=128, 2=256, 3=384, 4=512), and *latent* is the model-specific embedding tensor.
        """
        original_face_512, original_face_384, original_face_256, original_face_128 = (
            original_faces
        )

        dfm_model_instance = None
        input_face_affined = None
        dim = 1
        latent = None

        # FW-QUAL-09: apply_likeness_with_norm_preservation promoted to @staticmethod.
        # Use self._apply_likeness(...) everywhere below.

        # --- Inswapper128 Logic ---
        if swapper_model == "Inswapper128":
            # FS-ROBUST-01: calc_inswapper_latent may return None on emap failure
            _s_latent_np = self.worker.function_worker.calc_inswapper_latent(s_e)
            if _s_latent_np is None:
                print(
                    "[ERROR] calc_inswapper_latent returned None (emap unavailable). Skipping swap."
                )
                return input_face_affined, dfm_model_instance, dim, latent

            latent = (
                torch.from_numpy(_s_latent_np)
                .float()
                .to(self.worker.models_processor.device)
            )
            if parameters.get("FaceLikenessEnableToggle", False) and t_e is not None:
                _t_latent_np = self.worker.function_worker.calc_inswapper_latent(t_e)
                if _t_latent_np is None:
                    print(
                        "[ERROR] calc_inswapper_latent returned None for target face. Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, None
                dst_latent = (
                    torch.from_numpy(_t_latent_np)
                    .float()
                    .to(self.worker.models_processor.device)
                )
                latent = self._apply_likeness(latent, dst_latent, parameters)

            dim = 1
            if parameters["SwapperResSelection"] == "Auto":
                if tform.scale <= 1.00:
                    dim = 4
                    input_face_affined = original_face_512
                elif tform.scale <= 1.75:
                    dim = 3
                    input_face_affined = original_face_384
                elif tform.scale <= 2:
                    dim = 2
                    input_face_affined = original_face_256
                else:
                    dim = 1
                    input_face_affined = original_face_128
            else:
                if parameters["SwapperResSelection"] == "128":
                    dim = 1
                    input_face_affined = original_face_128
                elif parameters["SwapperResSelection"] == "256":
                    dim = 2
                    input_face_affined = original_face_256
                elif parameters["SwapperResSelection"] == "384":
                    dim = 3
                    input_face_affined = original_face_384
                elif parameters["SwapperResSelection"] == "512":
                    dim = 4
                    input_face_affined = original_face_512

        # --- AlphaFace Logic ---
        elif swapper_model == "AlphaFace":
            _s_latent_np = self.worker.function_worker.calc_swapper_latent_alphaface(
                s_e
            )
            if _s_latent_np is None:
                print(
                    "[ERROR] calc_swapper_latent_alphaface returned None. Skipping swap."
                )
                return input_face_affined, dfm_model_instance, dim, latent

            latent = (
                torch.from_numpy(_s_latent_np)
                .float()
                .to(self.worker.models_processor.device)
            )

            # The target projection is only consumed by Face Likeness, so skip it
            # (one 512x512 matmul per face per frame) whenever that is disabled.
            if parameters.get("FaceLikenessEnableToggle", False) and t_e is not None:
                _t_latent_np = (
                    self.worker.function_worker.calc_swapper_latent_alphaface(t_e)
                )
                if _t_latent_np is None:
                    print(
                        "[ERROR] calc_swapper_latent_alphaface returned None for the "
                        "target face. Skipping swap."
                    )
                    return input_face_affined, dfm_model_instance, dim, None
                dst_latent = (
                    torch.from_numpy(_t_latent_np)
                    .float()
                    .to(self.worker.models_processor.device)
                )
                latent = self._apply_likeness(latent, dst_latent, parameters)

            # Support 512px sub-pixel phase mode (dim=4) or standard 256px mode (dim=2)
            alpha_res = str(parameters.get("AlphaFaceResSelection", "256"))

            if alpha_res == "Auto":
                # Adjusted threshold to account for the mathematically
                # smaller (112/128) bounding box projection we inject in get_face_similarity_tform.
                if tform.scale <= 1.10:
                    dim = 4
                    input_face_affined = original_face_512
                else:
                    dim = 2
                    input_face_affined = original_face_256
            elif alpha_res == "512":
                dim = 4
                input_face_affined = original_face_512
            else:
                dim = 2
                input_face_affined = original_face_256

        # --- InStyleSwapper Logic ---
        elif swapper_model in (
            "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C",
        ):
            version = swapper_model[-1]
            _s_latent_np = self.worker.function_worker.calc_swapper_latent_iss(
                s_e, version
            )
            if _s_latent_np is None:
                return input_face_affined, dfm_model_instance, dim, latent
            latent = (
                torch.from_numpy(_s_latent_np)
                .float()
                .to(self.worker.models_processor.device)
            )
            if parameters.get("FaceLikenessEnableToggle", False) and t_e is not None:
                _t_latent_np = self.worker.function_worker.calc_swapper_latent_iss(
                    t_e, version
                )
                if _t_latent_np is not None:
                    dst_latent = (
                        torch.from_numpy(_t_latent_np)
                        .float()
                        .to(self.worker.models_processor.device)
                    )
                    latent = self._apply_likeness(latent, dst_latent, parameters)

            if (
                (
                    parameters["SwapModelSelection"] == "InStyleSwapper256 Version A"
                    and parameters["InStyleResAEnableToggle"]
                )
                or (
                    parameters["SwapModelSelection"] == "InStyleSwapper256 Version B"
                    and parameters["InStyleResBEnableToggle"]
                )
                or (
                    parameters["SwapModelSelection"] == "InStyleSwapper256 Version C"
                    and parameters["InStyleResCEnableToggle"]
                )
            ):
                dim = 4
                input_face_affined = original_face_512
            else:
                dim = 2
                input_face_affined = original_face_256

        # --- SimSwap Logic ---
        elif swapper_model == "SimSwap512":
            _s_latent_np = self.worker.function_worker.calc_swapper_latent_simswap512(
                s_e
            )
            if _s_latent_np is None:
                return input_face_affined, dfm_model_instance, dim, latent
            latent = (
                torch.from_numpy(_s_latent_np)
                .float()
                .to(self.worker.models_processor.device)
            )
            if parameters.get("FaceLikenessEnableToggle", False) and t_e is not None:
                _t_latent_np = (
                    self.worker.function_worker.calc_swapper_latent_simswap512(t_e)
                )
                if _t_latent_np is not None:
                    dst_latent = (
                        torch.from_numpy(_t_latent_np)
                        .float()
                        .to(self.worker.models_processor.device)
                    )
                    latent = self._apply_likeness(latent, dst_latent, parameters)
            dim = 4
            input_face_affined = original_face_512

        # --- GhostFace Logic ---
        # FW-QUAL-10: use GHOSTFACE_MODELS frozenset
        elif swapper_model in self.worker.GHOSTFACE_MODELS:
            _s_latent_np = self.worker.function_worker.calc_swapper_latent_ghost(s_e)
            if _s_latent_np is None:
                return input_face_affined, dfm_model_instance, dim, latent
            latent = (
                torch.from_numpy(_s_latent_np)
                .float()
                .to(self.worker.models_processor.device)
            )
            if parameters.get("FaceLikenessEnableToggle", False) and t_e is not None:
                _t_latent_np = self.worker.function_worker.calc_swapper_latent_ghost(
                    t_e
                )
                if _t_latent_np is not None:
                    dst_latent = (
                        torch.from_numpy(_t_latent_np)
                        .float()
                        .to(self.worker.models_processor.device)
                    )
                    latent = self._apply_likeness(latent, dst_latent, parameters)
            dim = 2
            input_face_affined = original_face_256

        # --- CSCS Logic ---
        elif swapper_model == "CSCS":
            _s_latent_np = self.worker.function_worker.calc_swapper_latent_cscs(s_e)
            if _s_latent_np is None:
                return input_face_affined, dfm_model_instance, dim, latent
            latent = (
                torch.from_numpy(_s_latent_np)
                .float()
                .to(self.worker.models_processor.device)
            )
            if parameters.get("FaceLikenessEnableToggle", False) and t_e is not None:
                _t_latent_np = self.worker.function_worker.calc_swapper_latent_cscs(t_e)
                if _t_latent_np is not None:
                    dst_latent = (
                        torch.from_numpy(_t_latent_np)
                        .float()
                        .to(self.worker.models_processor.device)
                    )
                    latent = self._apply_likeness(latent, dst_latent, parameters)
            dim = 2
            input_face_affined = original_face_256

        # --- DFM Logic ---
        elif swapper_model == "DeepFaceLive (DFM)" and dfm_model_name:
            # Explicitly notify FaceSwappers to unload the previous ONNX model
            # This prevents VRAM leaks when switching to heavy DFM models.
            self.worker.function_worker.manage_dfm_swapper_model_state(
                "DeepFaceLive (DFM)"
            )

            dfm_model_instance = self.worker.models_processor.load_dfm_model(
                dfm_model_name
            )
            if dfm_model_instance is not None:
                input_face_affined = original_face_512
            else:
                input_face_affined = None

            latent = []
            dim = 4

        return input_face_affined, dfm_model_instance, dim, latent

    def _fix_drift_and_texture(
        self,
        current_face: torch.Tensor,
        first_face: torch.Tensor,
    ) -> torch.Tensor:
        """
        Corrects spatial warping and restores skin texture without ghosting.

        OPTIMIZED:
        1. Thread-safe grid caching to prevent CUDA memory fragmentation.
        2. Precomputed GPU Gaussian Kernels to eliminate implicit Host-to-Device syncs.
        3. Masked LAB AdaIN to prevent background color pollution.
        4. Pure GPU affine matrix construction to prevent D2H blocking transfers.
        5. Hardcoded 5.0 pixel limit (tuned for 512x512) for micro-jitter correction.

        Args:
            current_face:  Current swapped face tensor [C, H, W] in range [0..1].
            first_face:    The uncorrupted first pass tensor [C, H, W].

        Returns:
            Corrected CHW float32 tensor in range [0..1].
        """
        if first_face is None:
            return current_face

        device = current_face.device
        C, H, W = current_face.shape

        # Initialize thread-safe cache for grids if it doesn't exist on this worker instance
        if not hasattr(self, "_drift_cache"):
            self._drift_cache: dict[tuple[int, int, str], dict[str, torch.Tensor]] = {}

        cache_key = (H, W, str(device))

        with torch.no_grad():
            curr_bchw = current_face.unsqueeze(0)
            first_bchw = first_face.unsqueeze(0)

            # --- 0. CACHE RETRIEVAL FOR ZERO-ALLOCATION GRIDS & KERNELS ---
            if cache_key not in self._drift_cache:
                y_coords = torch.arange(H, dtype=torch.float32, device=device)
                x_coords = torch.arange(W, dtype=torch.float32, device=device)
                Y_pix, X_pix = torch.meshgrid(y_coords, x_coords, indexing="ij")

                Y_norm = (Y_pix - H / 2) / (H / 2)
                X_norm = (X_pix - W / 2) / (W / 2)

                # Core mask for Center of Mass tracking
                dist_norm_core = torch.sqrt(X_norm**2 + (Y_norm / 1.2) ** 2)
                core_mask = (
                    torch.exp(-0.5 * (dist_norm_core / 0.4) ** 2)
                    .unsqueeze(0)
                    .unsqueeze(0)
                )

                # Spatial mask for peripheral anchoring
                dist_norm_spatial = torch.sqrt(X_norm**2 + (Y_norm / 0.5) ** 2)
                spatial_mask = torch.exp(
                    -0.5 * (dist_norm_spatial / 0.5) ** 2
                ).unsqueeze(0)
                spatial_mask = torch.clamp(spatial_mask, 0.0, 1.0)

                weights = torch.tensor(
                    [0.299, 0.587, 0.114], dtype=torch.float32, device=device
                ).view(1, 3, 1, 1)

                k_size = 51
                sigma = 15.0
                x_cord = torch.arange(k_size, dtype=torch.float32, device=device)
                x_cord = x_cord - (k_size - 1) / 2.0
                g = torch.exp(-(x_cord**2) / (2 * sigma**2))
                g = g / g.sum()
                # Separable 1D kernels: 2x51 MACs instead of 51x51 (2601 MACs), mathematically identical
                blob_kernel_h = g.view(1, 1, 1, k_size).contiguous()
                blob_kernel_v = g.view(1, 1, k_size, 1).contiguous()

                base_M = torch.eye(3, dtype=torch.float32, device=device)[
                    :2, :
                ].unsqueeze(0)

                self._drift_cache[cache_key] = {
                    "Y_pix": Y_pix,
                    "X_pix": X_pix,
                    "core_mask": core_mask,
                    "spatial_mask": spatial_mask,
                    "weights": weights,
                    "blob_kernel_h": blob_kernel_h,
                    "blob_kernel_v": blob_kernel_v,
                    "base_M": base_M,
                }

            cache = self._drift_cache[cache_key]
            Y_pix = cache["Y_pix"]
            X_pix = cache["X_pix"]
            core_mask = cache["core_mask"]
            spatial_mask = cache["spatial_mask"]
            weights = cache["weights"]
            blob_kernel_h = cache["blob_kernel_h"]
            blob_kernel_v = cache["blob_kernel_v"]
            base_M = cache["base_M"]

            # --- 1. ROBUST SUB-PIXEL DRIFT CORRECTION ---
            both_gray = (torch.cat([curr_bchw, first_bchw], dim=0) * weights).sum(
                dim=1, keepdim=True
            )

            padding = blob_kernel_h.shape[-1] // 2
            both_blob = F.conv2d(
                F.conv2d(both_gray, blob_kernel_h, padding=(0, padding)),
                blob_kernel_v,
                padding=(padding, 0),
            )
            curr_blob = both_blob[0:1]
            first_blob = both_blob[1:2]

            # Apply core mask to isolate face volume
            curr_blob_masked = curr_blob * core_mask
            first_blob_masked = first_blob * core_mask

            curr_mass = curr_blob_masked.sum() + 1e-8
            first_mass = first_blob_masked.sum() + 1e-8

            curr_cx = (curr_blob_masked * X_pix).sum() / curr_mass
            curr_cy = (curr_blob_masked * Y_pix).sum() / curr_mass

            first_cx = (first_blob_masked * X_pix).sum() / first_mass
            first_cy = (first_blob_masked * Y_pix).sum() / first_mass

            # Strict micro-jitter clamp (resolves high-iteration identity wash-out)
            max_drift = 5.0
            dx = torch.clamp(first_cx - curr_cx, -max_drift, max_drift)
            dy = torch.clamp(first_cy - curr_cy, -max_drift, max_drift)

            # OPTIMIZATION: Pure GPU Tensor Construction.
            # Avoids `M[:, 0, 2] = dx` which forces a CPU-GPU extraction stall.
            dx_view = dx.view(1, 1, 1)
            dy_view = dy.view(1, 1, 1)
            translations = torch.cat([dx_view, dy_view], dim=1)  # [1, 2, 1]
            M = torch.cat([base_M[:, :, :2], translations], dim=2)  # [1, 2, 3]

            curr_bchw = kgm.warp_affine(
                curr_bchw,
                M,
                dsize=(H, W),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            current_face = curr_bchw.squeeze(0)

            # --- 2. PERIPHERAL ANCHORING ---
            current_face = (current_face * spatial_mask) + (
                first_face * (1.0 - spatial_mask)
            )
            # Blend to dampen jitter
            current_face = (current_face * 0.85) + (first_face * 0.15)

            # --- 3. COLOR & LUMINANCE LOCK (Masked LAB AdaIN) ---
            curr_bchw_clamp = current_face.unsqueeze(0).clamp(0.0, 1.0)
            first_bchw_clamp = first_face.unsqueeze(0).clamp(0.0, 1.0)

            curr_lab = kc.rgb_to_lab(curr_bchw_clamp)
            first_lab = kc.rgb_to_lab(first_bchw_clamp)

            # Use the core mask to calculate statistics ONLY on the face, ignoring background
            # Expand mask to match LAB channels [1, 3, H, W]
            stat_mask = core_mask.expand_as(curr_lab)
            mask_sum = stat_mask.sum(dim=(2, 3), keepdim=True) + 1e-8

            # Masked Mean
            mean_curr = (curr_lab * stat_mask).sum(dim=(2, 3), keepdim=True) / mask_sum
            mean_first = (first_lab * stat_mask).sum(
                dim=(2, 3), keepdim=True
            ) / mask_sum

            # Masked Variance / Std
            var_curr = (((curr_lab - mean_curr) ** 2) * stat_mask).sum(
                dim=(2, 3), keepdim=True
            ) / mask_sum
            var_first = (((first_lab - mean_first) ** 2) * stat_mask).sum(
                dim=(2, 3), keepdim=True
            ) / mask_sum

            std_curr = torch.sqrt(var_curr) + 1e-6
            std_first = torch.sqrt(var_first) + 1e-6

            # Apply AdaIN
            matched_lab = (curr_lab - mean_curr) * (std_first / std_curr) + mean_first
            current_face = kc.lab_to_rgb(matched_lab).squeeze(0)

        return torch.clamp(current_face, 0.0, 1.0)

    def get_swapped_and_prev_face(
        self,
        output: torch.Tensor,
        input_face_affined: torch.Tensor,
        original_face_512: torch.Tensor,
        latent: torch.Tensor | list | None,
        itex: int,
        dim: int,
        swapper_model: str,
        dfm_model: Any | None,
        parameters: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Runs the swapper model inference and returns the swapped face tensor.

        Applies optional pre-swap sharpness, executes the swapper loop *itex* times
        (strength slider), and delegates to the architecture-specific branch
        (Inswapper, Ghost, SimSwap, InStyle, CSCS, or DFM).

        Args:
            output:             Pre-allocated output tensor (HWC float32, [0..1]).
            input_face_affined: Aligned face CHW tensor at the chosen resolution.
            original_face_512:  Unmodified 512-px face CHW uint8 tensor (used by DFM).
            latent:             Swapping latent computed by ``get_affined_face_dim_and_swapping_latents``.
            itex:               Number of inference iterations (from StrengthAmountSlider).
            dim:                Resolution multiplier (1=128, 2=256, 3=384, 4=512).
            swapper_model:      Active swapper name.
            dfm_model:          Loaded ``DFMModel`` instance, or ``None`` for non-DFM swappers.
            parameters:         Per-face parameter dict.

        Returns:
            Tuple ``(swap_chw_uint8, prev_face_hwc_float)``.

        Optimized to use reference swapping (Double Buffering) to minimize VRAM
        fragmentation during multi-iteration swaps (Strength/Iterations).
        """
        # Pre-process: Apply sharpness adjustment if requested
        if parameters["PreSwapSharpnessDecimalSlider"] != 1.0:
            input_face_affined = input_face_affined.permute(2, 0, 1)
            input_face_affined = v2.functional.adjust_sharpness(
                input_face_affined, parameters["PreSwapSharpnessDecimalSlider"]
            )
            input_face_affined = input_face_affined.permute(1, 2, 0)

        # Initialize tracking states using references to avoid unnecessary VRAM copies
        prev_face = input_face_affined
        first_pass_face = None
        # Strength mode 2 toggle
        use_mode_2 = parameters.get("StrengthMode2EnableToggle", False)

        # --- Inswapper128 Path ---
        if swapper_model == "Inswapper128":
            # Dynamically trigger batched path for resolutions > 128px
            _use_batched = dim > 1

            for k in range(itex):
                # Double Buffering: Update previous state reference before current pass
                prev_face = input_face_affined

                if _use_batched:
                    # ------ BATCHED PATH (dim > 1) ------
                    # Vectorized Pixel-Unshuffle (Space-to-Depth)
                    H_tgt = 128
                    W_tgt = 128

                    batch_input = (
                        input_face_affined.view(H_tgt, dim, W_tgt, dim, 3)
                        .permute(1, 3, 4, 0, 2)
                        .reshape(dim * dim, 3, H_tgt, W_tgt)
                        .contiguous()
                    )

                    batch_output = torch.empty_like(batch_input)

                    self.worker.function_worker.run_inswapper_batched(
                        batch_input, latent, batch_output
                    )

                    # OPTIMIZATION: Zero-Sync Fallback (run_ort_with_iobinding already calls io_binding.synchronize_outputs())
                    # Previously, `if zero_mask.any():` forced a Device-to-Host transfer,
                    # causing a massive global pipeline stall. We use `torch.where` to keep it 100% on GPU.
                    tile_sums = batch_output.abs().sum(dim=(1, 2, 3), keepdim=True)
                    zero_mask = tile_sums < 1.0
                    batch_output = torch.where(zero_mask, batch_input, batch_output)

                    # Vectorized Pixel-Shuffle (Depth-to-Space)
                    temp_output = (
                        batch_output.view(dim, dim, 3, H_tgt, W_tgt)
                        .permute(3, 0, 4, 1, 2)
                        .reshape(dim * H_tgt, dim * W_tgt, 3)
                        .contiguous()
                    )

                    # --- MODE 2 ---
                    if use_mode_2:
                        curr_chw = temp_output.permute(2, 0, 1)
                        if k == 0:
                            first_pass_face = (
                                curr_chw.clone()
                            )  # Store first pass for drift correction
                        else:
                            curr_chw = self._fix_drift_and_texture(
                                curr_chw, first_pass_face
                            )
                            temp_output = curr_chw.permute(1, 2, 0)

                    # Update working reference and final output buffer
                    input_face_affined = temp_output
                    output = torch.clamp(temp_output * 255.0, 0, 255)

                else:
                    # ------ SEQUENTIAL PATH (ORT providers or dim==1) ------
                    # Allocate iteration canvas
                    temp_output = input_face_affined.clone()
                    tile_inputs = []
                    tile_outputs = []
                    tile_coords = []

                    for j in range(dim):
                        for i in range(dim):
                            tile = input_face_affined[j::dim, i::dim]
                            t_in = tile.permute(2, 0, 1).contiguous().unsqueeze(0)
                            t_out = torch.empty_like(t_in)
                            tile_inputs.append(t_in)
                            tile_outputs.append(t_out)
                            tile_coords.append((j, i))

                    with torch.no_grad():
                        for idx in range(len(tile_inputs)):
                            self.worker.function_worker.run_inswapper(
                                tile_inputs[idx], latent, tile_outputs[idx]
                            )

                    for idx, (j, i) in enumerate(tile_coords):
                        # OPTIMIZATION: Zero-Sync Fallback for sequential path
                        t_in = tile_inputs[idx]
                        t_out = tile_outputs[idx]
                        res = torch.where(t_out.abs().sum() < 1.0, t_in, t_out)
                        temp_output[j::dim, i::dim] = res.squeeze(0).permute(1, 2, 0)

                    # --- MODE 2 ---
                    if use_mode_2:
                        curr_chw = temp_output.permute(2, 0, 1)
                        if k == 0:
                            first_pass_face = (
                                curr_chw.clone()
                            )  # Store first pass for drift correction
                        else:
                            curr_chw = self._fix_drift_and_texture(
                                curr_chw, first_pass_face
                            )
                            temp_output = curr_chw.permute(1, 2, 0)

                    input_face_affined = temp_output
                    output = torch.clamp(temp_output * 255.0, 0, 255)

        # --- AlphaFace Path ---
        elif swapper_model == "AlphaFace":
            _use_batched_512 = dim > 2

            for k in range(itex):
                prev_face = input_face_affined

                if _use_batched_512:
                    # Vectorized Pixel-Unshuffle (Space-to-Depth): 512x512 -> 4x(256x256)
                    dim_res = dim // 2  # 2x2 grid
                    H_tgt = 256
                    W_tgt = 256

                    batch_input = (
                        input_face_affined.view(H_tgt, dim_res, W_tgt, dim_res, 3)
                        .permute(1, 3, 4, 0, 2)
                        .reshape(dim_res * dim_res, 3, H_tgt, W_tgt)
                        .contiguous()
                    )

                    batch_output = torch.empty_like(batch_input)

                    if hasattr(
                        self.worker.function_worker, "run_swapper_alphaface_batched"
                    ):
                        self.worker.function_worker.run_swapper_alphaface_batched(
                            batch_input, latent, batch_output
                        )
                    else:
                        for b_i in range(dim_res * dim_res):
                            self.worker.function_worker.run_swapper_alphaface(
                                batch_input[b_i : b_i + 1],
                                latent,
                                batch_output[b_i : b_i + 1],
                            )

                    # Zero-sync validation check on device
                    tile_sums = batch_output.abs().sum(dim=(1, 2, 3), keepdim=True)
                    zero_mask = tile_sums < 1e-4
                    batch_output = torch.where(zero_mask, batch_input, batch_output)

                    # Vectorized Pixel-Shuffle (Depth-to-Space): 4x(256x256) -> 512x512
                    temp_output = (
                        batch_output.view(dim_res, dim_res, 3, H_tgt, W_tgt)
                        .permute(3, 0, 4, 1, 2)
                        .reshape(dim_res * H_tgt, dim_res * W_tgt, 3)
                        .contiguous()
                    )

                    # --- MODE 2 ---
                    if use_mode_2:
                        curr_chw = temp_output.permute(2, 0, 1)
                        if k == 0:
                            first_pass_face = curr_chw.clone()
                        else:
                            curr_chw = self._fix_drift_and_texture(
                                curr_chw, first_pass_face
                            )
                            temp_output = curr_chw.permute(1, 2, 0)

                    input_face_affined = temp_output
                    output = torch.clamp(temp_output * 255.0, 0, 255)

                else:
                    # Single 256x256 pass
                    input_face_disc = (
                        input_face_affined.permute(2, 0, 1).unsqueeze(0).contiguous()
                    )
                    # AlphaFace consumes and emits [0..1] RGB, so no range conversion.
                    swapper_output = torch.empty(
                        (1, 3, 256, 256),
                        dtype=torch.float32,
                        device=self.worker.models_processor.device,
                    )

                    self.worker.function_worker.run_swapper_alphaface(
                        input_face_disc, latent, swapper_output
                    )
                    # No blocking_stream_sync() here: run_ort_with_iobinding already
                    # calls io_binding.synchronize_outputs() before returning, which is
                    # the sync that actually orders ORT's stream against our reads.

                    swapper_output = swapper_output.squeeze(0)
                    # Zero-sync robustness check: keep the comparison on-device so a
                    # failed inference cannot stall the pipeline with a D2H transfer.
                    valid_output = torch.logical_and(
                        torch.isfinite(swapper_output).all(),
                        swapper_output.abs().mean() >= 1e-4,
                    )
                    swapper_output = torch.where(
                        valid_output,
                        swapper_output,
                        input_face_affined.permute(2, 0, 1),
                    )

                    # --- MODE 2 ---
                    if use_mode_2:
                        if k == 0:
                            first_pass_face = swapper_output.clone()
                        else:
                            swapper_output = self._fix_drift_and_texture(
                                swapper_output, first_pass_face
                            )

                    input_face_affined = swapper_output.permute(1, 2, 0)
                    output = torch.clamp(input_face_affined * 255.0, 0, 255)

        # --- InStyleSwapper Path ---
        elif swapper_model in (
            "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C",
        ):
            version = swapper_model[-1]
            dim_res = dim // 2
            for k in range(itex):
                prev_face = input_face_affined
                temp_output = input_face_affined.clone()
                tile_inputs = []
                tile_outputs = []
                tile_coords = []

                for j in range(dim_res):
                    for i in range(dim_res):
                        tile = input_face_affined[j::dim_res, i::dim_res]
                        t_in = tile.permute(2, 0, 1).contiguous().unsqueeze(0)
                        t_out = torch.empty_like(t_in)
                        tile_inputs.append(t_in)
                        tile_outputs.append(t_out)
                        tile_coords.append((j, i))

                with torch.no_grad():
                    for idx in range(len(tile_inputs)):
                        self.worker.function_worker.run_iss_swapper(
                            tile_inputs[idx], latent, tile_outputs[idx], version
                        )

                for idx, (j, i) in enumerate(tile_coords):
                    # MEM-11: zero-sync GPU fallback when a tile output is empty/invalid
                    res = torch.where(
                        tile_outputs[idx].sum() < 1.0,
                        tile_inputs[idx],
                        tile_outputs[idx],
                    )
                    temp_output[j::dim_res, i::dim_res] = res.squeeze(0).permute(
                        1, 2, 0
                    )

                # --- MODE 2 ---
                if use_mode_2:
                    curr_chw = temp_output.permute(2, 0, 1)
                    if k == 0:
                        first_pass_face = curr_chw.clone()
                    else:
                        curr_chw = self._fix_drift_and_texture(
                            curr_chw, first_pass_face
                        )
                        temp_output = curr_chw.permute(1, 2, 0)

                input_face_affined = temp_output
                output = torch.clamp(temp_output * 255.0, 0, 255)

        # --- SimSwap Path ---
        elif swapper_model == "SimSwap512":
            for k in range(itex):
                # Zero-clone optimization: Model generates a fresh tensor
                prev_face = input_face_affined
                input_face_disc = (
                    input_face_affined.permute(2, 0, 1).unsqueeze(0).contiguous()
                )
                swapper_output = torch.empty(
                    (1, 3, 512, 512),
                    dtype=torch.float32,
                    device=self.worker.models_processor.device,
                ).contiguous()

                self.worker.function_worker.run_swapper_simswap512(
                    input_face_disc, latent, swapper_output
                )

                # Robustness: zero-sync GPU fallback to input if output is empty (MEM-11)
                swapper_output = torch.where(
                    swapper_output.abs().max() < 1e-4,
                    input_face_disc,
                    swapper_output,
                )
                swapper_output = swapper_output.squeeze(0)

                # --- MODE 2 ---
                if use_mode_2:
                    if k == 0:
                        first_pass_face = swapper_output.clone()
                    else:
                        swapper_output = self._fix_drift_and_texture(
                            swapper_output, first_pass_face
                        )

                swapper_output_hwc = swapper_output.permute(1, 2, 0)
                input_face_affined = swapper_output_hwc
                output = torch.clamp(swapper_output_hwc * 255.0, 0, 255)

        # --- GhostFace Path ---
        elif swapper_model in self.worker.GHOSTFACE_MODELS:
            for k in range(itex):
                # Performance Optimization: Avoiding redundant VRAM allocations
                prev_face = input_face_affined

                # Model-specific preprocessing (Normalizing to [-1, 1])
                input_face_disc = torch.mul(input_face_affined, 255.0).permute(2, 0, 1)
                input_face_disc = torch.div(input_face_disc.float(), 127.5)
                input_face_disc = (
                    torch.sub(input_face_disc, 1).unsqueeze(0).contiguous()
                )

                swapper_output = torch.empty(
                    (1, 3, 256, 256),
                    dtype=torch.float32,
                    device=self.worker.models_processor.device,
                ).contiguous()

                self.worker.function_worker.run_swapper_ghostface(
                    input_face_disc, latent, swapper_output, swapper_model
                )

                swapper_output = swapper_output[0]
                # FW-BUG-11 / MEM-11: zero-sync GPU fallback when output is near-zero
                # (input_face_affined is [H,W,3] in [0,1]; GhostFace uses [-1,1] CHW)
                swapper_output = torch.where(
                    swapper_output.abs().mean() < 0.01,
                    input_face_affined.permute(2, 0, 1) * 2.0 - 1.0,
                    swapper_output,
                )

                # --- MODE 2 ---
                if use_mode_2:
                    # Post-processing and drift correction
                    swapper_output = torch.add(torch.mul(swapper_output, 127.5), 127.5)
                    curr_chw = torch.div(swapper_output, 255.0)

                    if k == 0:
                        first_pass_face = curr_chw.clone()
                    else:
                        curr_chw = self._fix_drift_and_texture(
                            curr_chw, first_pass_face
                        )

                    input_face_affined = curr_chw.permute(1, 2, 0)
                    output = torch.clamp(input_face_affined * 255.0, 0, 255)
                else:
                    swapper_output = swapper_output.permute(1, 2, 0)
                    swapper_output = torch.add(torch.mul(swapper_output, 127.5), 127.5)

                    input_face_affined = torch.div(swapper_output, 255.0)
                    output = torch.clamp(swapper_output, 0, 255)

        # --- CSCS Path ---
        elif swapper_model == "CSCS":
            for k in range(itex):
                prev_face = input_face_affined
                input_face_disc = input_face_affined.permute(2, 0, 1)
                input_face_disc = v2.functional.normalize(
                    input_face_disc, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=False
                )
                input_face_disc = input_face_disc.unsqueeze(0).contiguous()

                swapper_output = torch.empty(
                    (1, 3, 256, 256),
                    dtype=torch.float32,
                    device=self.worker.models_processor.device,
                ).contiguous()

                self.worker.function_worker.run_swapper_cscs(
                    input_face_disc, latent, swapper_output
                )

                swapper_output = swapper_output.squeeze(0)
                # N-H06: Zero-sync GPU fallback when CSCS fails to load (zeroed output
                # would otherwise map to 0.5 -> solid mid-gray 128 square).
                _cscs_valid = torch.logical_and(
                    torch.isfinite(swapper_output).all(),
                    swapper_output.abs().mean() >= 1e-4,
                )
                swapper_output = torch.where(
                    _cscs_valid,
                    torch.add(torch.mul(swapper_output, 0.5), 0.5),
                    input_face_affined.permute(2, 0, 1),
                )

                # --- MODE 2 ---
                if use_mode_2:
                    if k == 0:
                        first_pass_face = swapper_output.clone()
                    else:
                        swapper_output = self._fix_drift_and_texture(
                            swapper_output, first_pass_face
                        )

                    input_face_affined = swapper_output.permute(1, 2, 0)
                    output = torch.clamp(input_face_affined * 255.0, 0, 255)
                else:
                    input_face_affined = swapper_output.permute(1, 2, 0)
                    output = torch.clamp(input_face_affined * 255.0, 0, 255)

        # --- DeepFaceLive (DFM) Path ---
        elif swapper_model == "DeepFaceLive (DFM)" and dfm_model:
            if itex <= 0:
                output = input_face_affined * 255.0
            else:
                width, height = dfm_model.get_input_res()
                dfm_input = original_face_512
                if (height, width) != tuple(original_face_512.shape[-2:]):
                    dfm_input = v2.functional.resize(
                        original_face_512.float(),
                        [height, width],
                        interpolation=v2.InterpolationMode.BILINEAR,
                        antialias=True,
                    ).to(original_face_512.dtype)

                # Execute DFM inference with thread-safety lock (dfm_model.convert syncs its own I/O binding)
                with self.worker.models_processor.dfm_inference_lock:
                    out_celeb, celeb_mask, face_mask = dfm_model.convert(
                        dfm_input,
                        parameters["DFMAmpMorphSlider"] / 100,
                        rct=parameters["DFMRCTColorToggle"],
                        settings={
                            name: parameters.get(key, 0) / 100
                            for name, key in (
                                ("style_guidance", "DFMStyleSlider"),
                                ("latent_sharpen", "DFMLatentSharpenSlider"),
                                ("projection_sharpen", "DFMProjectionSharpenSlider"),
                            )
                        },
                    )

                # Standardize output scale without forcing a GPU->CPU sync (MEM-11)
                _out_f = out_celeb.float()
                if out_celeb.dtype == torch.uint8:
                    out_celeb_float = _out_f / 255.0
                else:
                    out_celeb_float = torch.where(
                        _out_f.max() > 2.0, _out_f / 255.0, _out_f
                    )
                if parameters.get("DFMMaskToggle", True):
                    out_celeb_float = self._cut_with_dfm_masks(
                        out_celeb_float, celeb_mask, face_mask, input_face_affined
                    )

                # N-H05: Preserve prev_face = input_face_affined for fractional strength (< 100%,
                # itex == 1), and out_celeb_float for > 100% (itex > 1) so 150% stays 100% DFM.
                prev_face = input_face_affined if itex == 1 else out_celeb_float
                input_face_affined = out_celeb_float
                output = out_celeb_float * 255.0

        # Prepare final CHW tensor and resize back to canonical template size (512)
        output = output.permute(2, 0, 1)
        assert self.worker.t512 is not None, (
            "t512 transform must be initialized before swapping"
        )
        swap = self.worker.t512(output)
        return swap, prev_face

    @staticmethod
    def _cut_with_dfm_masks(
        face: torch.Tensor,
        celeb_mask: torch.Tensor,
        face_mask: torch.Tensor,
        original: torch.Tensor,
    ) -> torch.Tensor:
        """Keeps of a DFM picture what both masks of the model call a face.

        The model also returns a background, blurred or black, that must not be pasted.
        All the pictures are HWC, the new face at the size of the model.
        """

        def chw(image: torch.Tensor) -> torch.Tensor:
            image = image.float() / (255.0 if image.dtype == torch.uint8 else 1.0)
            return image.permute(2, 0, 1).unsqueeze(0)

        size = tuple(original.shape[:2])
        mask = torch.minimum(chw(celeb_mask), chw(face_mask))
        mask = F.interpolate(mask, size=size, mode="bilinear", align_corners=False)
        # A little inside the edge of the mask, where the background starts to show.
        mask = -F.max_pool2d(-mask, 9, 1, 4)
        mask = v2.functional.gaussian_blur(mask, [17, 17], [4.0, 4.0])
        face = F.interpolate(chw(face), size=size, mode="bicubic", align_corners=False)
        cut = torch.lerp(chw(original), face.clamp(0, 1), mask.clamp(0, 1))
        return cut.squeeze(0).permute(1, 2, 0)

    def get_border_mask(self, parameters: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Creates the border fade mask based on sliders, supporting independent blurs for each edge.
        Returns a tuple of (blurred_mask, sharp_mask).
        """
        device = self.worker.models_processor.device

        if not parameters.get("BordermaskEnableToggle", False):
            base_mask = torch.ones((1, 128, 128), dtype=torch.float32, device=device)
            return base_mask, base_mask.clone()

        top: int = parameters["BorderTopSlider"]
        left: int = parameters["BorderLeftSlider"]
        right: int = 128 - parameters["BorderRightSlider"]
        bottom: int = 128 - parameters["BorderBottomSlider"]

        # P3-02: clamp border values instead of assert (assert is disabled under -O)
        left = max(0, min(left, 128))
        right = max(left, min(right, 128))
        top = max(0, min(top, 128))
        bottom = max(top, min(bottom, 128))

        blur_top = int(parameters.get("TopBorderBlurSlider", 8))
        blur_bottom = int(parameters.get("BottomBorderBlurSlider", 8))
        blur_left = int(parameters.get("LeftBorderBlurSlider", 8))
        blur_right = int(parameters.get("RightBorderBlurSlider", 8))

        cache_key = (
            str(device),
            top,
            bottom,
            left,
            right,
            blur_top,
            blur_bottom,
            blur_left,
            blur_right,
        )
        cached = self._border_mask_cache.get(cache_key)
        if cached is not None:
            self._border_mask_cache.move_to_end(cache_key)
            return cached[0].clone(), cached[1].clone()

        # Initialize base 1x128x128 mask immediately to save an unsqueeze operation
        base_mask = torch.ones((1, 128, 128), dtype=torch.float32, device=device)

        # 1. Create the sharp composite mask for reference / calculations
        border_mask_calc = base_mask.clone()
        border_mask_calc[:, :top, :] = 0
        border_mask_calc[:, bottom:, :] = 0
        border_mask_calc[:, :, :left] = 0
        border_mask_calc[:, :, right:] = 0

        # 2. Create independent half-plane masks for each edge
        mask_top = base_mask.clone()
        mask_top[:, :top, :] = 0

        mask_bottom = base_mask.clone()
        mask_bottom[:, bottom:, :] = 0

        mask_left = base_mask.clone()
        mask_left[:, :, :left] = 0

        mask_right = base_mask.clone()
        mask_right[:, :, right:] = 0

        # 3. Helper closure to calculate kernel and apply blur safely
        def apply_blur(mask: torch.Tensor, blur_amount: int) -> torch.Tensor:
            blur_kernel_size = blur_amount * 2 + 1
            if blur_kernel_size > 1:
                sigma_val = float(max(blur_amount * 0.15 + 0.1, 1e-6))
                return faceutil.gaussian_blur_fast(
                    mask,
                    kernel_size=blur_kernel_size,
                    sigma=sigma_val,
                )
            return mask

        # 4. Apply independent edge blurs
        mask_top = apply_blur(mask_top, blur_top)
        mask_bottom = apply_blur(mask_bottom, blur_bottom)
        mask_left = apply_blur(mask_left, blur_left)
        mask_right = apply_blur(mask_right, blur_right)

        # 5. Combine the masks by multiplying them element-wise for perfect corner blending
        border_mask = mask_top * mask_bottom * mask_left * mask_right

        if len(self._border_mask_cache) >= 32:
            self._border_mask_cache.popitem(last=False)
        self._border_mask_cache[cache_key] = (border_mask, border_mask_calc)

        return border_mask.clone(), border_mask_calc.clone()

    def get_dynamic_side_mask(
        self, yaw_deg, pitch_deg, height, width, device, parameters, kps_5, tform
    ):
        """
        Smart Profile Masking:
        Instead of a blind gradient, this uses the projected eye positions to ensure
        we NEVER mask the eyes.
        """
        mask = torch.ones((1, height, width), dtype=torch.float32, device=device)
        if not parameters.get("ProfileAngleMaskEnableToggle", False):
            return mask

        start_angle = parameters.get("ProfileAngleMaskThresholdSlider", 20)
        max_strength = parameters.get("ProfileAngleMaskStrengthSlider", 100) / 100.0

        if tform is not None:
            kps_proj = tform(kps_5)
            le_x, re_x = kps_proj[0][0], kps_proj[1][0]
        else:
            le_x, re_x = width * 0.35, width * 0.65

        le_x_norm = np.clip(le_x / width, 0.0, 1.0)
        re_x_norm = np.clip(re_x / width, 0.0, 1.0)
        eye_safety_margin = 0.05

        abs_yaw = abs(yaw_deg)
        if abs_yaw > start_angle:
            angle_excess = max(0, abs_yaw - start_angle)
            strength_yaw = min(angle_excess / 45.0, 1.0) * max_strength
            linspace_x = torch.linspace(0, 1, width, device=device).view(1, 1, width)

            if yaw_deg > 0:
                # Looking Right -> Mask Left side
                fade_end = max(0.0, le_x_norm - eye_safety_margin)
                if fade_end > 0.05:
                    grad_yaw = torch.clamp(linspace_x / fade_end, 0, 1)
                    grad_yaw = 1.0 - (1.0 - grad_yaw) * strength_yaw
                    mask = mask * grad_yaw
            else:
                # Looking Left -> Mask Right side
                fade_start = min(1.0, re_x_norm + eye_safety_margin)
                if fade_start < 0.95:
                    mask_r = 1.0 - torch.clamp(
                        (linspace_x - fade_start) / (1.0 - fade_start), 0.0, 1.0
                    )
                    grad_yaw = 1.0 - (1.0 - mask_r) * strength_yaw
                    mask = mask * grad_yaw
        return mask

    def _apply_restorer_with_auto(
        self,
        swap: torch.Tensor,
        swap2: torch.Tensor,
        swap_original2: torch.Tensor,
        original_face_512: torch.Tensor,
        mask_forcalc_512: torch.Tensor,
        parameters: dict,
        tform_scale: float,
        debug: bool,
        debug_info: dict,
        slot_id: int,
    ) -> torch.Tensor:
        """
        FW-QUAL-01/02: Shared helper for Restoration-2 auto-blend logic.

        Applies auto sharpness-driven alpha blending (or Gaussian blur fallback)
        between `swap_original2` (pre-restorer) and `swap2` (post-restorer).
        When auto mode is disabled, applies a simple weighted blend.

        Args:
            swap:             Current swap tensor (not used directly, but returned as output).
            swap2:            Restorer output tensor.
            swap_original2:   Snapshot of swap *before* restorer was applied.
            original_face_512: Original face tensor (used by face_restorer_auto).
            mask_forcalc_512: Mask tensor for sharpness calculation.
            parameters:       Per-face parameters dict.
            tform_scale:      Similarity-transform scale (used as scale_factor).
            debug:            Whether debug mode is active.
            debug_info:       Mutable dict for debug annotations; key is f'Restore2_{slot_id}'.
            slot_id:          Restorer slot identifier (2 for both callers).

        Returns:
            Updated swap tensor after blending.
        """
        debug_key = f"Restore2_{slot_id}"
        if parameters["FaceRestorerAutoEnable2Toggle"]:
            alpha_restorer2 = float(parameters["FaceRestorerBlend2Slider"]) / 100.0
            adjust_sharpness2 = float(parameters["FaceRestorerAutoSharpAdjust2Slider"])
            scale_factor2 = round(tform_scale, 2)
            automasktoggle2 = parameters["FaceRestorerAutoMask2EnableToggle"]
            automaskadjust2 = parameters[
                "FaceRestorerAutoSharpMask2AdjustDecimalSlider"
            ]
            automaskblur2 = 3
            restore_mask = mask_forcalc_512.clone()

            alpha_auto2, blur_value2 = self.face_restorer_auto(
                original_face_512.clone(),
                swap_original2.clone(),
                swap2,
                alpha_restorer2,
                adjust_sharpness2,
                scale_factor2,
                debug,
                restore_mask,
                automasktoggle2,
                automaskadjust2,
                automaskblur2,
            )

            if blur_value2 > 0:
                k_size = int(2 * blur_value2 + 1)
                s_val = float(blur_value2 * 0.1)
                swap = faceutil.gaussian_blur_fast(
                    swap_original2, kernel_size=k_size, sigma=s_val
                )
                debug_info[debug_key] = f": {-blur_value2:.2f}"
            elif isinstance(alpha_auto2, torch.Tensor):
                swap = swap2 * alpha_auto2 + swap_original2 * (1 - alpha_auto2)
            elif alpha_auto2 != 0:
                swap = swap2 * alpha_auto2 + swap_original2 * (1 - alpha_auto2)
                if debug:
                    debug_info[debug_key] = f": {alpha_auto2 * 100:.2f}"
            else:
                swap = swap_original2
                if debug:
                    debug_info[debug_key] = f": {alpha_auto2 * 100:.2f}"
        else:
            alpha_restorer2 = float(parameters["FaceRestorerBlend2Slider"]) / 100.0
            swap = (
                torch.lerp(swap_original2.float(), swap2.float(), alpha_restorer2)
                .to(swap2.dtype)
                .contiguous()
            )
        return swap

    def _detect_mouth_action_score(
        self,
        face_bbox: "np.ndarray | None" = None,
        vr_crop_chw: "torch.Tensor | np.ndarray | None" = None,
        bbox_frame_size: "tuple[int, int] | None" = None,
        source_frame_chw: "torch.Tensor | None" = None,
    ) -> "float | None":
        """Run the mouth action detector on a face-region crop.

        For standard mode pass ``face_bbox`` ([x1,y1,x2,y2]) — the function crops
        ``self.frame`` at 2× scale around the bbox so the head and mouth surroundings
        are included without flooding the model with irrelevant background.

        For VR180 mode pass ``vr_crop_chw`` (the 512×512 perspective crop tensor) —
        that image is already a focused face region and is used directly.

        Falls back to the full frame when neither argument is supplied.

        Returns a positive float on detection, or None (no detection) so that the
        MouthOpennessState occlusion-timeout can bridge short missed-frame gaps.
        """
        from app.processors.mouth_action_detector import MouthActionDetector

        try:
            detector = MouthActionDetector.get(
                models_processor=getattr(self.worker, "models_processor", None)
            )
        except TypeError:
            detector = MouthActionDetector.get()
        if not detector.available:
            if not getattr(self, "_mouth_action_detector_warned", False):
                err = detector.load_error or "unknown error"
                print(f"[WARN] Mouth action detector unavailable: {err}")
                self._mouth_action_detector_warned = True
            return None

        _accepts_cuda_tensor = bool(getattr(detector, "supports_cuda_tensor", False))
        _source_frame = (
            source_frame_chw if source_frame_chw is not None else self.worker.frame
        )
        if vr_crop_chw is not None:
            # VR perspective crop — pass CUDA tensor directly when detector supports it
            if isinstance(vr_crop_chw, torch.Tensor):
                if _accepts_cuda_tensor and vr_crop_chw.is_cuda:
                    img_chw_np = vr_crop_chw
                else:
                    img_chw_np = vr_crop_chw.contiguous().cpu().numpy().astype(np.uint8)
            else:
                img_chw_np = np.asarray(vr_crop_chw, dtype=np.uint8)
        elif face_bbox is not None and _source_frame is not None:
            # Standard mode — crop source frame at 2× scale around the face bbox.
            # _source_frame may be an HWC uint8 numpy array (OpenCV) or a
            # CHW (3, H, W) uint8 CUDA tensor (PyNvVideoCodec NVDEC or rotated working frame).
            frame = _source_frame
            is_chw_tensor = isinstance(frame, torch.Tensor)
            if is_chw_tensor:
                if frame.ndim != 3:
                    return None
                _, fh, fw = frame.shape
            else:
                fh, fw = frame.shape[:2]
            x1, y1, x2, y2 = (
                float(face_bbox[0]),
                float(face_bbox[1]),
                float(face_bbox[2]),
                float(face_bbox[3]),
            )

            # N-M04 / FW-MOUTH-1: Rescale bbox from working-frame space back to
            # original self.worker.frame space when dimensions differ (e.g. sub-512px
            # upscale or manual rotation), even when the face is in the top-left quadrant.
            if bbox_frame_size is not None:
                bw, bh = int(bbox_frame_size[0]), int(bbox_frame_size[1])
                if bw > 0 and bh > 0 and (bw != fw or bh != fh):
                    _ratio_w_down = fw / float(bw)
                    _ratio_h_down = fh / float(bh)
                    x1 *= _ratio_w_down
                    x2 *= _ratio_w_down
                    y1 *= _ratio_h_down
                    y2 *= _ratio_h_down
            else:
                _bbox_max = max(x2, y2)
                if _bbox_max > max(fw, fh) + 8 and (fw < 512 or fh < 512):
                    if fw <= fh:
                        _new_w, _new_h = 512, int(512 * fh / fw)
                    else:
                        _new_h, _new_w = 512, int(512 * fw / fh)
                    _ratio_w_down = fw / float(_new_w)
                    _ratio_h_down = fh / float(_new_h)
                    x1 *= _ratio_w_down
                    x2 *= _ratio_w_down
                    y1 *= _ratio_h_down
                    y2 *= _ratio_h_down
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            half_w, half_h = x2 - x1, y2 - y1
            crop_x1, crop_y1 = max(0, int(cx - half_w)), max(0, int(cy - half_h))
            crop_x2, crop_y2 = min(fw, int(cx + half_w)), min(fh, int(cy + half_h))
            if is_chw_tensor:
                crop_chw = frame[:, crop_y1:crop_y2, crop_x1:crop_x2]
                if crop_chw.numel() == 0:
                    return None
                if _accepts_cuda_tensor and crop_chw.is_cuda:
                    img_chw_np = crop_chw
                else:
                    img_chw_np = crop_chw.contiguous().cpu().numpy().astype(np.uint8)
            else:
                crop_hwc = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                if crop_hwc.size == 0:
                    return None
                img_chw_np = np.transpose(crop_hwc, (2, 0, 1))
        elif _source_frame is not None:
            # Fallback — full frame
            frame = _source_frame
            if isinstance(frame, torch.Tensor):
                if frame.numel() == 0:
                    return None
                if _accepts_cuda_tensor and frame.is_cuda:
                    img_chw_np = frame
                else:
                    img_chw_np = frame.contiguous().cpu().numpy().astype(np.uint8)
            else:
                if frame.size == 0:
                    return None
                img_chw_np = np.transpose(frame, (2, 0, 1))
        else:
            return None

        raw_score = detector.score(img_chw_np)
        # Return None on no detection so the state machine uses the occlusion grace period
        return raw_score if raw_score > 0.0 else None

    def _apply_auto_mouth(
        self,
        params: dict,
        target_fb: Any,
        face_bbox: "np.ndarray | None" = None,
        vr_crop_chw: "torch.Tensor | np.ndarray | None" = None,
        precomputed_ratio: "float | None" = None,
        use_precomputed_ratio: bool = False,
        bbox_frame_size: "tuple[int, int] | None" = None,
        source_frame_chw: "torch.Tensor | None" = None,
        enable_iris: bool = True,
    ) -> dict:
        """Check auto-mouth state and, if active, return a modified params dict.

        'Expression Restorer' mode: takes precedence over the face expression
        restorer's lip settings while preserving the user's eye/brow/general
        restorer configuration. When auto-mouth deactivates, the original restorer
        settings resume automatically for lips.

        'Face Parser Only' mode: applies face-parser mouth masks only, no
        expression transfer — faster, no mouth-position update.

        Returns *params* unchanged (same object) when disabled or not triggered.
        """
        if enable_iris:
            from app.processors import iris_color

            params = iris_color.prepare_parameters(params, target_fb, self.worker)

        if not params.get("AutoMouthExpressionEnableToggle", False):
            return params

        from app.processors.mouth_openness import MouthOpennessState

        _alpha = params.get("AutoMouthEMAAlphaDecimalSlider", 0.65)
        _threshold = params.get("AutoMouthOpenThresholdDecimalSlider", 0.50)
        # None = no detection; triggers occlusion grace period in state machine.
        if use_precomputed_ratio:
            _ratio: float | None = precomputed_ratio
        else:
            _ratio = self._detect_mouth_action_score(
                face_bbox=face_bbox,
                vr_crop_chw=vr_crop_chw,
                bbox_frame_size=bbox_frame_size,
                source_frame_chw=source_frame_chw,
            )

        with self._MOUTH_STATE_LOCK:
            _state: MouthOpennessState | None = getattr(
                target_fb, "mouth_openness_state", None
            )
            if _state is None:
                target_fb.mouth_openness_state = MouthOpennessState()
                _state = target_fb.mouth_openness_state

            # FW-MOUTH-2: When the worker is servicing a stopped-frame preview
            # (single-frame mode), every refresh re-evaluates the SAME underlying
            # frame. None-ratios from transient bbox/setting toggles must not accrue
            # an occlusion penalty — otherwise toggling color transfer on a stopped
            # frame slowly decays the EMA past the deactivate threshold and the user
            # cannot re-enable auto-mouth without resuming playback.
            _single_frame_mode = bool(getattr(self.worker, "is_single_frame", False))
            _auto_active, _ema_value = _state.update(
                _ratio, _alpha, _threshold, single_frame_mode=_single_frame_mode
            )

            _exclude_upper_teeth = bool(
                params.get("AutoMouthExcludeUpperTeethToggle", False)
            )
            _was_auto_active = bool(
                getattr(target_fb, "_auto_mouth_prev_active", False)
            )
            target_fb._auto_mouth_prev_active = _auto_active

        if not _auto_active:
            return params

        _base_strength = params.get("AutoMouthExpressionStrengthDecimalSlider", 1.00)
        _normalize = params.get("AutoMouthNormalizeLipsToggle", True)
        _restore_mode = params.get(
            "AutoMouthRestoreModeSelection", "Expression Restorer"
        )
        # Proportional strength ramp: smooth fade-in from threshold to threshold+ramp.
        _ramp_range = max(_threshold * 0.5, 0.04)
        _proportion = min(1.0, max(0.0, (_ema_value - _threshold) / _ramp_range))
        _strength = _base_strength * _proportion

        # Skip entirely when strength is negligible — avoids a full warp-decode cycle.
        # Still apply FaceParser overrides (teeth exclusion) even at low strength.
        if _strength < 0.01:
            if _exclude_upper_teeth:
                _p = params.copy() if hasattr(params, "copy") else dict(params)
                _p["FaceParserEnableToggle"] = True
                _p["AutoMouthUpperTeethExcludeActive"] = True
                return _p
            return params

        _p = params.copy() if hasattr(params, "copy") else dict(params)

        # --- Face-parser mouth override (applied in both modes) ---
        _mouth_val = int(params.get("AutoMouthMouthParserSlider", 1))
        _upper_val = int(params.get("AutoMouthUpperLipParserSlider", 3))
        _lower_val = int(params.get("AutoMouthLowerLipParserSlider", 17))
        if _mouth_val > 0 or _upper_val > 0 or _lower_val > 0 or _exclude_upper_teeth:
            _p["FaceParserEnableToggle"] = True
        _p["MouthParserSlider"] = _mouth_val
        _p["UpperLipParserSlider"] = _upper_val
        _p["LowerLipParserSlider"] = _lower_val
        _p["AutoMouthUpperTeethExcludeActive"] = _exclude_upper_teeth

        if _restore_mode == "Face Parser Only":
            # Mask-only mode: do not touch the expression restorer.
            return _p

        # --- Expression Restorer mode ---
        # Auto mouth takes precedence over restorer lip settings; eyes/brows/general
        # are preserved from the user's existing restorer configuration.
        _user_enabled = params.get("FaceExpressionEnableBothToggle", False)
        _user_mode = params.get("FaceExpressionModeSelection", "Advanced")
        _user_region = str(params.get("FaceExpressionAnimationRegionSelection", "all"))

        _p["FaceExpressionEnableBothToggle"] = True
        _p["FaceExpressionBeforeTypeSelection"] = "Beginning"

        if _user_enabled and _user_mode == "Advanced":
            # Keep user's Advanced-mode eye/brow/general settings; force lips only.
            _p["FaceExpressionModeSelection"] = "Advanced"
            _p["FaceExpressionLipsToggle"] = True
            _p["FaceExpressionFriendlyFactorLipsDecimalSlider"] = _strength
            _p["FaceExpressionRelativeLipsToggle"] = True
            _p["FaceExpressionRetargetingLipsBothEnableToggle"] = _normalize
            _p["FaceExpressionRetargetingLipsMultiplierBothDecimalSlider"] = 1.0
            # Eyes, brows, general keep user values from _p (shallow copy of params).

        elif _user_enabled and _user_mode == "Simple":
            # Convert Simple → Advanced, preserving eye motion if user had 'all' region.
            _had_eyes = "eyes" in _user_region or "all" in _user_region
            _user_factor = float(
                params.get("FaceExpressionFriendlyFactorDecimalSlider", 1.0)
            )
            _p["FaceExpressionModeSelection"] = "Advanced"
            _p["FaceExpressionLipsToggle"] = True
            _p["FaceExpressionFriendlyFactorLipsDecimalSlider"] = _strength
            _p["FaceExpressionRelativeLipsToggle"] = True
            _p["FaceExpressionRetargetingLipsBothEnableToggle"] = _normalize
            _p["FaceExpressionRetargetingLipsMultiplierBothDecimalSlider"] = 1.0
            # Carry user's Simple eye factor over if they had eye motion.
            _p["FaceExpressionEyesToggle"] = _had_eyes
            if _had_eyes:
                _p["FaceExpressionFriendlyFactorEyesDecimalSlider"] = _user_factor
                _p["FaceExpressionRelativeEyesToggle"] = True
            _p["FaceExpressionBrowsToggle"] = False
            _p["FaceExpressionGeneralToggle"] = False

        else:
            # Restorer was disabled: enable Simple mode for lips (or region from UI).
            _region = params.get("AutoMouthAnimationRegionSelection", "lips")
            _p["FaceExpressionModeSelection"] = "Simple"
            _p["FaceExpressionAnimationRegionSelection"] = _region
            _p["FaceExpressionFriendlyFactorDecimalSlider"] = _strength
            _p["FaceExpressionNormalizeLipsEnableToggle"] = _normalize
            _p["FaceExpressionNormalizeLipsThresholdDecimalSlider"] = 0.03
            _p["FaceExpressionNeutralDecimalSlider"] = 1.0
            _p["FaceExpressionLipsToggle"] = False
            _p["FaceExpressionEyesToggle"] = False
            _p["FaceExpressionBrowsToggle"] = False
            _p["FaceExpressionGeneralToggle"] = False

        return _p

    @torch.no_grad()
    def _blend_frequency_separation(
        self,
        primary_face: torch.Tensor,
        secondary_face: torch.Tensor,
        alpha: float,
        radius: int = 4,
        coring_limit: float = 16.0,
    ) -> torch.Tensor:
        """
        Transfers high-frequency micro-texture from secondary_face onto primary_face
        in CIE-LAB color space while locking macro facial geometry and shape.

        Args:
            primary_face:   Base structural face tensor [3, H, W] in range [0..255].
            secondary_face: Detailed texture face tensor [3, H, W] in range [0..255].
            alpha:          Texture injection strength [0.0..1.0].
            radius:         Gaussian blur radius controlling separation frequency.
            coring_limit:   Soft-knee amplitude threshold in 8-bit scale [1.0..50.0].

        Returns:
            Blended tensor [3, H, W] in primary_face.dtype.
        """
        if alpha <= 0.0:
            return primary_face

        device: torch.device = primary_face.device
        p_f: torch.Tensor = primary_face.float().clamp(0.0, 255.0) / 255.0
        s_f: torch.Tensor = secondary_face.float().clamp(0.0, 255.0) / 255.0

        # 1. Convert to CIE-LAB color space: L in [0..100], A/B in [-128..127]
        p_lab: torch.Tensor = kc.rgb_to_lab(p_f.unsqueeze(0))
        s_lab: torch.Tensor = kc.rgb_to_lab(s_f.unsqueeze(0))

        L_p: torch.Tensor = p_lab[:, 0:1, :, :]
        L_s: torch.Tensor = s_lab[:, 0:1, :, :]
        AB_p: torch.Tensor = p_lab[:, 1:3, :, :]

        # 2. Low-frequency Gaussian decomposition on Luminance
        r: int = max(1, int(radius))
        k_size: int = int(r * 2 + 1)
        sigma_val: float = float(max(r * 0.5, 0.1))

        L_p_low: torch.Tensor = faceutil.gaussian_blur_fast(
            L_p, kernel_size=k_size, sigma=sigma_val
        )
        L_s_low: torch.Tensor = faceutil.gaussian_blur_fast(
            L_s, kernel_size=k_size, sigma=sigma_val
        )

        # 3. High-frequency extraction on Luminance
        L_p_high: torch.Tensor = L_p - L_p_low
        L_s_high: torch.Tensor = L_s - L_s_low

        # 4. Soft-Knee Amplitude Coring in LAB L-space (scaled from 8-bit scale to [0..100])
        coring_scaled: float = float(coring_limit) * (100.0 / 255.0)
        L_s_high_cored: torch.Tensor = coring_scaled * torch.tanh(
            L_s_high / max(coring_scaled, 1e-4)
        )

        # 5. Spatial Gating (Discrepancy + Sobel Edge Attenuation)
        low_diff: torch.Tensor = torch.abs(L_p_low - L_s_low)
        diff_min: float = 10.0 * (100.0 / 255.0)
        diff_span: float = 20.0 * (100.0 / 255.0)
        disc_gate: torch.Tensor = torch.clamp(
            1.0 - (low_diff - diff_min) / diff_span, 0.0, 1.0
        )

        sobel_x: torch.Tensor = self.kernel_sobel_x.to(device)
        sobel_y: torch.Tensor = self.kernel_sobel_y.to(device)

        gx_p: torch.Tensor = F.conv2d(L_p_low / 100.0, sobel_x, padding=1)
        gy_p: torch.Tensor = F.conv2d(L_p_low / 100.0, sobel_y, padding=1)
        grad_p: torch.Tensor = torch.sqrt(gx_p * gx_p + gy_p * gy_p + 1e-6)

        gx_s: torch.Tensor = F.conv2d(L_s_low / 100.0, sobel_x, padding=1)
        gy_s: torch.Tensor = F.conv2d(L_s_low / 100.0, sobel_y, padding=1)
        grad_s: torch.Tensor = torch.sqrt(gx_s * gx_s + gy_s * gy_s + 1e-6)

        macro_edges: torch.Tensor = torch.maximum(grad_p, grad_s)
        edge_gate: torch.Tensor = torch.clamp(
            1.0 - (macro_edges - 0.10) / 0.20, 0.0, 1.0
        )

        transfer_mask: torch.Tensor = disc_gate * edge_gate
        transfer_mask = faceutil.gaussian_blur_fast(
            transfer_mask, kernel_size=5, sigma=1.5
        )

        # 6. High-Frequency Micro-Texture Injection onto Locked Primary Base
        effective_alpha: torch.Tensor = float(alpha) * transfer_mask
        L_high_blended: torch.Tensor = torch.lerp(
            L_p_high, L_s_high_cored, effective_alpha
        )
        L_final: torch.Tensor = torch.clamp(L_p_low + L_high_blended, 0.0, 100.0)

        # 7. Reconstruction to sRGB using locked primary chrominance (AB_p)
        lab_final: torch.Tensor = torch.cat([L_final, AB_p], dim=1)
        rgb_final: torch.Tensor = kc.lab_to_rgb(lab_final).squeeze(0)

        return (
            torch.clamp(rgb_final * 255.0, 0.0, 255.0)
            .to(primary_face.dtype)
            .contiguous()
        )

    @timed("Face Alignment")
    @torch.no_grad()
    def swap_core(
        self,
        img: torch.Tensor,
        kps_5: np.ndarray,
        kps: np.ndarray | None = None,  # FW-ROBUST-06: changed default False -> None
        kps_203: np.ndarray | None = None,  # NEW: Dedicated 203 points
        s_e: np.ndarray | None = None,
        t_e: np.ndarray | None = None,
        parameters: dict[str, Any] | None = None,
        control: dict[str, Any] | None = None,
        dfm_model_name: str | None = None,
        is_perspective_crop: bool = False,
        kv_map: dict[str, Any] | None = None,
        yawnet_deg: float | None = None,
        source_img_for_crop: torch.Tensor | None = None,
        neighbor_faces_kps5: list[np.ndarray] | None = None,
        raw_kps_5: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Core function for face swapping. Handles:
        1. Alignment and Scaling.
        2. Swapping (Model inference).
        3. Blending and Masking (XSeg, Occluder, Texture Transfer).
        4. Color Correction.
        5. Restoration (GFPGAN/CodeFormer).
        6. Reverse alignment (Untransform).
        """
        valid_s_e = s_e if isinstance(s_e, np.ndarray) else None
        valid_t_e = t_e if isinstance(t_e, np.ndarray) else None
        parameters = parameters if parameters is not None else {}
        control = control if control is not None else {}
        swapper_model = parameters["SwapModelSelection"]
        itex = 1  # FW-BUG-10: default before any branching to prevent NameError
        geom_kps_5 = raw_kps_5 if raw_kps_5 is not None else kps_5

        # OPTIMIZED: Lightweight functional resize wrapper to prevent VRAM fragmentation
        # and GC stutters caused by inline v2.Resize class instantiation.
        def _resize_func(
            tensor: torch.Tensor, target_shape: tuple[int, int], is_mask: bool = True
        ) -> torch.Tensor:
            return v2.functional.resize(
                tensor,
                [target_shape[0], target_shape[1]],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=not is_mask,
            )

        debug = False
        debug_info: dict[str, str] = {}

        tform = self.worker.get_face_similarity_tform(swapper_model, kps_5)

        # --- Preserve the unmodified matrix strictly for final paste-back ---
        # We must use the original bounds to paste the canvas back. If we use a scaled inverse,
        # the scale operations mathematically cancel out in the final frame.
        tform_original = tform

        # FW-PERF-5: use promoted instance-attribute transforms (initialized in
        # set_scaling_transforms) instead of constructing new objects each call
        t512_mask = self.worker.t512_mask
        t128_mask = self.worker.t128_mask
        assert t512_mask is not None, (
            "t512_mask must be initialized via set_scaling_transforms before swap_core"
        )
        assert t128_mask is not None, (
            "t128_mask must be initialized via set_scaling_transforms before swap_core"
        )

        _face_interp = (
            "bicubic"
            if parameters.get(
                "FaceAlignmentInterpolationSelection",
                parameters.get("FaceAlignmentInterpolation", "Bilinear"),
            )
            == "Bicubic"
            else "bilinear"
        )

        # Determine if only 256px crop is needed: only safe if both primary and secondary swappers are AlphaFace
        sec_enabled = parameters.get("SecondarySwapperEnableToggle", False)
        sec_model = parameters.get("SecondarySwapModelSelection", "AlphaFace")
        _only_256 = (swapper_model == "AlphaFace") and (
            not sec_enabled or sec_model == "AlphaFace"
        )

        crop_source_img = (
            source_img_for_crop if source_img_for_crop is not None else img
        )
        original_face_512, original_face_384, original_face_256, original_face_128 = (
            self.worker.get_transformed_and_scaled_faces(
                tform, crop_source_img, interp_mode=_face_interp, only_256=_only_256
            )
        )
        # Preserve unscaled target crops so target-frame masks (Occluder/XSeg/CLIPs/
        # FaceParser/HairMatting) still cover 100% of the original head contour when
        # FaceScaleAmountSlider shrinks the swapped face (< 0).
        original_face_512_unscaled = original_face_512
        original_face_256_unscaled = original_face_256
        face_scale_shrinking = False
        shrink_pad_bounds: tuple[int, int, int, int] | None = None

        # --- OPTIMIZATION / FIX: Synchronized Pixel & Keypoint Face Scaling ---
        _COMPATIBLE_ARCFACE_MODELS: frozenset[str] = frozenset(
            {
                "Inswapper128",
                "AlphaFace",
                "InStyleSwapper256 Version A",
                "InStyleSwapper256 Version B",
                "InStyleSwapper256 Version C",
            }
        )
        alphaface_scale_val = 1.0
        crop_scale_matrix: np.ndarray | None = None
        _uses_alphaface = (swapper_model == "AlphaFace") or (
            sec_enabled
            and sec_model == "AlphaFace"
            and swapper_model in _COMPATIBLE_ARCFACE_MODELS
        )
        if parameters.get("FaceAdjEnableToggle", False):
            scale_val = 1.0 + (parameters.get("FaceScaleAmountSlider", 0) / 100.0)
            if scale_val != 1.0:
                if _uses_alphaface:
                    # AlphaFace rigidly enforces canonical geometry and distorts if the input tensor is padded.
                    # We bypass input padding and defer scaling strictly to the paste-back inverse matrix.
                    alphaface_scale_val = scale_val
                else:
                    face_scale_shrinking = scale_val < 1.0
                    # 1. Scale the primary 512 canvas pixels for flexible models (Inswapper, SimSwap, etc.)
                    _, h, w = original_face_512.shape
                    new_h, new_w = (
                        max(1, int(h * scale_val)),
                        max(1, int(w * scale_val)),
                    )

                    resized = v2.functional.resize(
                        original_face_512,
                        [new_h, new_w],
                        interpolation=v2.InterpolationMode.BICUBIC,
                        antialias=True,
                    )

                    if scale_val < 1.0:
                        pad_l = (w - new_w) // 2
                        pad_r = w - new_w - pad_l
                        pad_t = (h - new_h) // 2
                        pad_b = h - new_h - pad_t
                        shrink_pad_bounds = (pad_t, h - pad_b, pad_l, w - pad_r)
                        # N-H07: Use edge replication instead of solid black 0-padding so
                        # downstream AutoColor, Differencing, Texture, and FaceParser are
                        # never poisoned by artificial black borders.
                        original_face_512 = F.pad(
                            resized.unsqueeze(0),
                            (pad_l, pad_r, pad_t, pad_b),
                            mode="replicate",
                        ).squeeze(0)
                    else:
                        crop_t = (new_h - h) // 2
                        crop_l = (new_w - w) // 2
                        original_face_512 = v2.functional.crop(
                            resized, crop_t, crop_l, h, w
                        )

                    # 2. Cascade changes to down-res variants used by specific swappers/masks
                    original_face_256 = _resize_func(
                        original_face_512, (256, 256), is_mask=False
                    )
                    if _only_256:
                        original_face_384 = original_face_512
                        original_face_128 = original_face_256
                    else:
                        original_face_384 = _resize_func(
                            original_face_512, (384, 384), is_mask=False
                        )
                        original_face_128 = _resize_func(
                            original_face_512, (128, 128), is_mask=False
                        )

                    # 3. Mathematically shift the coordinate matrix so Restorers track the new pixel locations
                    scale_matrix = np.array(
                        [
                            [scale_val, 0.0, 256.0 * (1.0 - scale_val)],
                            [0.0, scale_val, 256.0 * (1.0 - scale_val)],
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=np.float32,
                    )

                    # Update tform. Because Python assigns objects by reference, tform_original
                    # remains safely pointing to the unscaled bounds.
                    crop_scale_matrix = scale_matrix
                    tform = trans.SimilarityTransform(
                        matrix=scale_matrix @ tform.params
                    )

        mask_orig_face_512 = (
            original_face_512_unscaled if face_scale_shrinking else original_face_512
        )
        mask_orig_face_256 = (
            original_face_256_unscaled if face_scale_shrinking else original_face_256
        )

        # OPTIMIZATION: Transform full-frame smoothed 203 keypoints to the 512x512 crop space
        kps_all_crop = None
        if kps_203 is not None and len(kps_203) == 203 and not np.all(kps_203 == 0):
            raw_kps_crop = tform(kps_203)
            kps_all_crop = np.array(raw_kps_crop, dtype=np.float32)
        elif kps is not None and len(kps) == 203 and not np.all(kps == 0):
            raw_kps_crop = tform(kps)
            kps_all_crop = np.array(raw_kps_crop, dtype=np.float32)

        # Compute canonical 512px landmark references for shaping and restorers
        M_ref = cast(np.ndarray, tform.params)[0:2]
        ones_column_ref = np.ones((kps_5.shape[0], 1), dtype=np.float32)
        kps_ref = np.hstack([kps_5, ones_column_ref]) @ M_ref.T

        # --- PRE-SWAP FACE SHAPING (Target Proportion Preparation) ---
        apply_pre_swap_shaping = (
            parameters.get("FaceShapingEnableToggle", False)
            and parameters.get("FaceShapingPreSwapToggle", False)
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
        )
        if apply_pre_swap_shaping:
            original_face_512 = self.worker.function_worker.apply_face_shaping_gpu(
                original_face_512, kps_ref, parameters
            )

            # Invalidate precomputed 203 landmarks so LivePortrait/Recast re-detects
            # on the deformed contour rather than using desynchronized coordinates
            kps_all_crop = None

            # Re-derive sub-resolution crops so models consuming 128/256/384 receive the shaped canvas
            original_face_256 = _resize_func(
                original_face_512, (256, 256), is_mask=False
            )
            if _only_256:
                original_face_384 = original_face_512
                original_face_128 = original_face_256
            else:
                original_face_384 = _resize_func(
                    original_face_512, (384, 384), is_mask=False
                )
                original_face_128 = _resize_func(
                    original_face_512, (128, 128), is_mask=False
                )

            if not face_scale_shrinking:
                mask_orig_face_512 = original_face_512
                mask_orig_face_256 = original_face_256

        original_faces = (
            original_face_512,
            original_face_384,
            original_face_256,
            original_face_128,
        )
        swap = original_face_512
        # Lazy prev_face: only computed if StrengthEnableToggle actually needs it.
        prev_face: torch.Tensor | None = None

        # --- SWAPPING INFERENCE ---
        phase(f"Swap ({swapper_model})")
        if valid_s_e is not None or (
            swapper_model == "DeepFaceLive (DFM)" and dfm_model_name
        ):
            input_face_affined, dfm_model_instance, dim, latent = (
                self.get_affined_face_dim_and_swapping_latents(
                    original_faces,
                    swapper_model,
                    dfm_model_name,
                    valid_s_e,
                    valid_t_e,
                    parameters,
                    debug,
                    tform,
                )
            )

            # FW-BUG-03: guard input_face_affined is None (latent computation failed)
            if input_face_affined is None:
                swap = original_face_512
            else:
                itex = 1
                if parameters.get("StrengthEnableToggle", False):
                    itex = ceil(parameters["StrengthAmountSlider"] / 100.0)

                output_size = int(128 * dim)
                input_face_affined = input_face_affined.permute(1, 2, 0).contiguous()
                input_face_affined = torch.div(input_face_affined, 255.0)
                # Avoid allocating a 3 MB zeroed output buffer when itex > 0 overwrites it.
                output = (
                    input_face_affined
                    if itex > 0
                    else torch.zeros(
                        (output_size, output_size, 3),
                        dtype=torch.float32,
                        device=self.worker.models_processor.device,
                    )
                )

                swap, prev_face = self.get_swapped_and_prev_face(
                    output,
                    input_face_affined,
                    original_face_512,
                    latent,
                    itex,
                    dim,
                    swapper_model,
                    dfm_model_instance,
                    parameters,
                )

                # Finalize Primary Swap Strength Blend
                if parameters.get("StrengthEnableToggle", False):
                    if itex == 0:
                        swap = original_face_512.clone()
                    else:
                        if prev_face is None:
                            prev_face = torch.div(
                                original_face_512.float(), 255.0
                            ).permute(1, 2, 0)
                        alpha = np.mod(parameters["StrengthAmountSlider"], 100) * 0.01
                        if alpha == 0:
                            alpha = 1.0
                        prev_face = (
                            torch.mul(prev_face, 255.0).clamp(0, 255).permute(2, 0, 1)
                        )
                        if prev_face.shape[-1] != swap.shape[-1]:
                            # Using functional resize for RGB buffer (antialias=True is fine here)
                            prev_face = _resize_func(
                                prev_face,
                                (swap.shape[-2], swap.shape[-1]),
                                is_mask=False,
                            )
                        swap = (
                            torch.lerp(prev_face.float(), swap.float(), alpha)
                            .to(swap.dtype)
                            .contiguous()
                        )
                prev_face = None
                output = None
                input_face_affined = None

                # --- SECONDARY SWAPPING INFERENCE ---
                # STRICT VRAM & LATENT GUARD: Only execute if BOTH primary and secondary models
                # share the exact same Inswapper128ArcFace latent space representation.
                if (
                    sec_enabled
                    and swapper_model in _COMPATIBLE_ARCFACE_MODELS
                    and sec_model in _COMPATIBLE_ARCFACE_MODELS
                ):
                    sec_parameters = (
                        parameters.copy()
                        if hasattr(parameters, "copy")
                        else dict(parameters)
                    )
                    # N-M01: Set SwapModelSelection and InStyleRes{A,B,C}EnableToggle
                    # so InStyleSwapper256 respects SecondarySwapperResSelection.
                    sec_parameters["SwapModelSelection"] = sec_model

                    # Map Secondary Resolution
                    sec_res_choice = str(
                        parameters.get("SecondarySwapperResSelection", "Auto")
                    )
                    sec_parameters["SwapperResSelection"] = sec_res_choice
                    sec_parameters["AlphaFaceResSelection"] = sec_res_choice
                    if sec_model in (
                        "InStyleSwapper256 Version A",
                        "InStyleSwapper256 Version B",
                        "InStyleSwapper256 Version C",
                    ):
                        if sec_res_choice == "512":
                            sec_instyle_512 = True
                        elif sec_res_choice == "Auto":
                            sec_instyle_512 = bool(
                                tform is not None
                                and getattr(tform, "scale", 2.0) <= 1.00
                            )
                        else:
                            sec_instyle_512 = False
                        sec_parameters[f"InStyleRes{sec_model[-1]}EnableToggle"] = (
                            sec_instyle_512
                        )

                    # Map Unified Secondary Strength based on Master Toggle
                    strength_enabled = parameters.get("StrengthEnableToggle", False)
                    if strength_enabled:
                        sec_amount = parameters.get(
                            "SecondaryStrengthAmountSlider", 100
                        )
                    else:
                        sec_amount = (
                            100  # Force exactly 1 pass if master strength is disabled
                        )

                    sec_parameters["StrengthEnableToggle"] = strength_enabled
                    sec_parameters["StrengthMode2EnableToggle"] = parameters.get(
                        "StrengthMode2EnableToggle", False
                    )
                    sec_parameters["StrengthAmountSlider"] = sec_amount

                    # 1. Calculate latents and affined face for secondary model
                    sec_input, sec_dfm, sec_dim, sec_latent = (
                        self.get_affined_face_dim_and_swapping_latents(
                            original_faces,
                            sec_model,
                            dfm_model_name,
                            valid_s_e,
                            valid_t_e,
                            sec_parameters,
                            debug,
                            tform,
                        )
                    )

                    if sec_input is not None:
                        sec_itex = ceil(sec_amount / 100.0)

                        if (
                            sec_itex == 0
                        ):  # This only happens if slider is explicitly set to 0 and toggle is ON
                            sec_swap = original_face_512.clone()
                            del sec_input, sec_latent
                        else:
                            sec_input_chw = (
                                sec_input.permute(1, 2, 0).contiguous().div(255.0)
                            )
                            sec_output = sec_input_chw

                            # 2. Run inference for secondary model with full iteration count
                            sec_swap, sec_prev_face = self.get_swapped_and_prev_face(
                                sec_output,
                                sec_input_chw,
                                original_face_512,
                                sec_latent,
                                sec_itex,
                                sec_dim,
                                sec_model,
                                sec_dfm,
                                sec_parameters,
                            )

                            # 3. Apply fractional Strength blend to secondary swap (only if enabled)
                            if strength_enabled:
                                sec_alpha = np.mod(sec_amount, 100) * 0.01
                                if sec_alpha == 0:
                                    sec_alpha = 1.0

                                sec_prev_face = (
                                    torch.mul(sec_prev_face, 255.0)
                                    .clamp(0, 255)
                                    .permute(2, 0, 1)
                                )
                                if sec_prev_face.shape[-1] != sec_swap.shape[-1]:
                                    sec_prev_face = _resize_func(
                                        sec_prev_face,
                                        (sec_swap.shape[-2], sec_swap.shape[-1]),
                                        is_mask=False,
                                    )
                                sec_swap = (
                                    torch.lerp(
                                        sec_prev_face.float(),
                                        sec_swap.float(),
                                        sec_alpha,
                                    )
                                    .to(sec_swap.dtype)
                                    .contiguous()
                                )

                            del (
                                sec_output,
                                sec_input,
                                sec_input_chw,
                                sec_latent,
                                sec_prev_face,
                            )

                        # 4. Match dimensions if necessary
                        if sec_swap.shape[-1] != swap.shape[-1]:
                            sec_swap = _resize_func(
                                sec_swap,
                                (swap.shape[-2], swap.shape[-1]),
                                is_mask=False,
                            )

                        # 5. Blend tensors (Linear Lerp or Frequency Separation)
                        blend_alpha = (
                            float(
                                parameters.get("SecondarySwapperBlendAmountSlider", 50)
                            )
                            / 100.0
                        )

                        if parameters.get("SecondaryTextureOnlyEnableToggle", False):
                            tex_radius = int(
                                parameters.get("SecondaryTextureRadiusSlider", 4)
                            )
                            tex_coring = float(
                                parameters.get(
                                    "SecondaryTextureCoringDecimalSlider", 16.0
                                )
                            )
                            swap = self._blend_frequency_separation(
                                primary_face=swap,
                                secondary_face=sec_swap,
                                alpha=blend_alpha,
                                radius=tex_radius,
                                coring_limit=tex_coring,
                            )
                        else:
                            swap = (
                                torch.lerp(swap.float(), sec_swap.float(), blend_alpha)
                                .to(swap.dtype)
                                .contiguous()
                            )
                        del sec_swap
                elif sec_enabled:
                    if debug:
                        debug_info["Sec_Swapper_Skipped"] = "Incompatible ArcFace Model"
        else:
            swap = original_face_512

        # When FaceScaleAmountSlider < 0 shrunk the non-AlphaFace swap canvas with
        # zero-padding, restore the padded border pixels from the unscaled target face
        # so unscaled masks (Occluder/XSeg) never paste black padding stripes.
        if face_scale_shrinking and shrink_pad_bounds is not None:
            _pt, _pb, _pl, _pr = shrink_pad_bounds
            _sh, _sw = swap.shape[1], swap.shape[2]
            _bg_fill = original_face_512_unscaled
            if _bg_fill.shape[1] != _sh or _bg_fill.shape[2] != _sw:
                _bg_fill = _resize_func(_bg_fill, (_sh, _sw), is_mask=False)
            _bg_fill = _bg_fill.to(dtype=swap.dtype)
            _orig_h, _orig_w = original_face_512.shape[1], original_face_512.shape[2]
            _sy = _sh / float(_orig_h)
            _sx = _sw / float(_orig_w)
            _y0 = max(0, min(_sh, int(round(_pt * _sy))))
            _y1 = max(_y0, min(_sh, int(round(_pb * _sy))))
            _x0 = max(0, min(_sw, int(round(_pl * _sx))))
            _x1 = max(_x0, min(_sw, int(round(_pr * _sx))))
            _filled_swap = _bg_fill.clone()
            _filled_swap[:, _y0:_y1, _x0:_x1] = swap[:, _y0:_y1, _x0:_x1]
            swap = _filled_swap

        # Release multi-resolution source crops & swapper intermediates no longer needed (MEM-07)
        original_face_512_unscaled = None
        original_face_256_unscaled = None
        original_face_384 = None
        original_face_256 = None
        original_face_128 = None
        del original_faces
        output = None
        input_face_affined = None
        latent = None
        prev_face = None
        sec_latent = None

        # --- DYNAMIC MASKS INITIALIZATION ---
        phase("Masks and Blending")
        current_swap_h, current_swap_w = swap.shape[1], swap.shape[2]
        yaw_deg, pitch_deg = faceutil.calc_face_yaw_pitch(geom_kps_5)

        # Degrees away from facing the camera, for the occluder / XSeg profile safeguard
        # only. When YawNet ran for this face we use its true full-circle angle; without
        # it we fall back to the 5-landmark pseudo-degrees.
        #
        # Deliberately NOT substituted into yaw_deg itself: yaw_deg feeds
        # get_dynamic_side_mask, whose ProfileAngleMaskThresholdSlider is calibrated in
        # those pseudo-degrees, so swapping the scale underneath it would silently change
        # what every saved user setting means.
        if yawnet_deg is not None:
            guard_yaw_deg = self.worker.function_worker.yaw_from_frontal(yawnet_deg)
        else:
            guard_yaw_deg = min(abs(float(yaw_deg)), 90.0)
        side_mask = self.get_dynamic_side_mask(
            yaw_deg,
            pitch_deg,
            current_swap_h,
            current_swap_w,
            self.worker.models_processor.device,
            parameters,
            geom_kps_5,
            tform,
        )

        # FW-PERF-09: skip get_border_mask entirely when the toggle is off
        if parameters.get("BordermaskEnableToggle", False):
            border_mask, border_mask_calc = self.get_border_mask(parameters)
            if (
                border_mask.shape[1] != current_swap_h
                or border_mask.shape[2] != current_swap_w
            ):
                border_mask = _resize_func(
                    border_mask, (current_swap_h, current_swap_w), is_mask=True
                )
                border_mask_calc = _resize_func(
                    border_mask_calc, (current_swap_h, current_swap_w), is_mask=True
                )
            border_mask = border_mask * side_mask
            border_mask_calc = border_mask_calc * side_mask
        else:
            border_mask = side_mask
            border_mask_calc = side_mask

        # BLEND MASKS (Soft edges, Alpha compositing)
        # border_mask is applied once during final mask post-processing so neither
        # swap_mask nor swap_mask_noFP ever squares border_mask.
        mask_device = self.worker.models_processor.device
        swap_mask = torch.ones(
            (1, current_swap_h, current_swap_w),
            dtype=torch.float32,
            device=mask_device,
        )
        need_swap_mask_noFP = bool(
            parameters.get("FaceEditorEnableToggle", False)
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
        )
        swap_mask_noFP = (
            torch.ones(
                (1, current_swap_h, current_swap_w),
                dtype=torch.float32,
                device=mask_device,
            )
            if need_swap_mask_noFP
            else None
        )
        # CORE STATS MASKS (Hard binary inner-face mask for AutoColor, VGG, AutoRestorer, Denoiser)
        # Do NOT clip core_stats_mask by the unblurred rectangular border_mask_calc, or
        # Transfer Texture / Differencing inherit a hard horizontal top-border cutoff inside
        # the blurred border feather zone; border_mask is applied softly to swap_mask at the end.
        core_stats_mask = torch.ones(
            (1, current_swap_h, current_swap_w),
            dtype=torch.float32,
            device=mask_device,
        )

        # Removed shared tensor 'BgExclude' which was causing state bleeding
        # (Race Conditions) between unconnected features. Explicit allocation is safer.
        base_shape = (1, 512, 512)
        diff_mask = torch.ones(base_shape, dtype=torch.float32, device=mask_device)
        texture_mask_view = torch.ones(
            base_shape, dtype=torch.float32, device=mask_device
        )
        texture_exclude_512 = torch.ones(
            base_shape, dtype=torch.float32, device=mask_device
        )

        # Stats mask pointers updated as Occluder, XSeg, and Semantic Occlusion Gate run
        calc_mask = core_stats_mask.clone()
        calc_mask_dill = core_stats_mask.clone()
        mask_forcalc_512 = core_stats_mask.clone()

        # Track single-execution mask stages so pre-restorer Denoiser can reuse
        # Occluder / XSeg masks without running duplicate neural inferences.
        occluder_applied = False
        xseg_applied = False
        semantic_gate_applied = False
        labels_orig_512: torch.Tensor | None = None

        def _apply_occluder_stage() -> None:
            nonlocal swap_mask, swap_mask_noFP, core_stats_mask
            nonlocal calc_mask, calc_mask_dill, mask_forcalc_512, occluder_applied
            if occluder_applied or not parameters.get("OccluderEnableToggle", False):
                return
            if mask_orig_face_256 is not None:
                occ_input_256 = mask_orig_face_256
            else:
                t256_local = self.worker.t256
                assert t256_local is not None, (
                    "t256 must be initialized via set_scaling_transforms"
                )
                occ_input_256 = t256_local(mask_orig_face_512)
            occ_raw_mask = self.worker.function_worker.apply_occlusion(
                occ_input_256,
                parameters["OccluderSizeSlider"],
                parameters=parameters,
                original_face_512=mask_orig_face_512,
                yaw_deg=guard_yaw_deg,
            )
            if occ_raw_mask.shape[-1] != swap_mask.shape[-1]:
                occ_raw_mask = _resize_func(
                    occ_raw_mask,
                    (swap_mask.shape[-2], swap_mask.shape[-1]),
                    is_mask=True,
                )

            # Constrain core stats mask using the sharp pre-blur Occluder mask
            # so AutoColor, VGG, AutoRestorer, and Denoiser ignore occluded objects.
            occ_core_binary = (occ_raw_mask > 0.5).float()
            candidate_core = core_stats_mask * occ_core_binary
            core_stats_mask = torch.where(
                candidate_core.sum() >= 10.0,
                candidate_core,
                core_stats_mask,
            )
            calc_mask = core_stats_mask.clone()
            calc_mask_dill = core_stats_mask.clone()
            mask_forcalc_512 = core_stats_mask.clone()

            # Blur only the Occluder mask itself (never downstream FaceParser/RestoreEyes)
            occ_blur = int(parameters.get("OccluderXSegBlurSlider", 0) or 0)
            if occ_blur > 0:
                occ_k_size = occ_blur * 2 + 1
                occ_sigma = float((occ_blur + 1) * 0.2)
                occ_blend_mask = faceutil.gaussian_blur_fast(
                    occ_raw_mask, kernel_size=occ_k_size, sigma=occ_sigma
                )
            else:
                occ_blend_mask = occ_raw_mask

            swap_mask.mul_(occ_blend_mask)
            if swap_mask_noFP is not None:
                if swap_mask_noFP.shape[-1] != occ_blend_mask.shape[-1]:
                    swap_mask_noFP = _resize_func(
                        swap_mask_noFP,
                        (occ_blend_mask.shape[-2], occ_blend_mask.shape[-1]),
                        is_mask=True,
                    )
                swap_mask_noFP.mul_(occ_blend_mask)
            occluder_applied = True

        def _apply_xseg_stage(
            mouth_mask_512: torch.Tensor | None = None,
            inner_mouth_prot_512: torch.Tensor | None = None,
        ) -> None:
            nonlocal swap_mask, swap_mask_noFP
            nonlocal calc_mask, calc_mask_dill, mask_forcalc_512, xseg_applied
            if xseg_applied or not parameters.get("DFLXSegEnableToggle", False):
                return

            t256_near_local = self.worker.t256_near
            assert t256_near_local is not None, (
                "t256_near must be initialized via set_scaling_transforms"
            )
            if mask_orig_face_256 is not None:
                img_xseg_256 = mask_orig_face_256
            else:
                t256_local = self.worker.t256
                assert t256_local is not None, (
                    "t256 must be initialized via set_scaling_transforms"
                )
                img_xseg_256 = t256_local(mask_orig_face_512)
            mouth_256 = None
            inner_mouth_prot_256 = None
            xseg_mouth_active = bool(
                parameters.get("XSegMouthEnableToggle", False)
                and (
                    parameters.get("DFLXSegSizeSlider", 0)
                    != parameters.get("DFLXSeg2SizeSlider", 0)
                    or parameters.get("OccluderXSegBlurSlider", 0)
                    != parameters.get("XSeg2BlurSlider", 0)
                )
            )
            if xseg_mouth_active and mouth_mask_512 is not None:
                mouth_256 = t256_near_local(mouth_mask_512.unsqueeze(0))
            if (
                parameters.get("XSegExcludeInnerMouthToggle", False)
                and inner_mouth_prot_512 is not None
            ):
                inner_mouth_prot_256 = t256_near_local(
                    inner_mouth_prot_512.unsqueeze(0)
                ).squeeze(0)

            (
                img_mask_256,
                mask_forcalc_256,
                mask_forcalc_dill_256,
                outpred_noFP_256,
            ) = self.worker.function_worker.apply_dfl_xseg(
                img_xseg_256,
                -parameters["DFLXSegSizeSlider"],
                mouth_256 if mouth_256 is not None else 0,
                parameters,
                inner_mouth_mask=inner_mouth_prot_256,
                yaw_deg=guard_yaw_deg,
            )

            # 1. Update Blend Masks (swap_mask and swap_mask_noFP)
            # XSeg blurs its own mask internally; do NOT re-blur swap_mask here,
            # as swap_mask may already hold FaceParser / RestoreEyes masks.
            if img_mask_256.shape[-1] != swap_mask.shape[-1]:
                img_mask_res = _resize_func(
                    img_mask_256,
                    (swap_mask.shape[-2], swap_mask.shape[-1]),
                    is_mask=True,
                )
                outpred_noFP_res = (
                    _resize_func(
                        outpred_noFP_256,
                        (swap_mask.shape[-2], swap_mask.shape[-1]),
                        is_mask=True,
                    )
                    if swap_mask_noFP is not None
                    else None
                )
            else:
                img_mask_res = img_mask_256
                outpred_noFP_res = (
                    outpred_noFP_256 if swap_mask_noFP is not None else None
                )

            if (
                swap_mask_noFP is not None
                and outpred_noFP_res is not None
                and swap_mask_noFP.shape[-1] != outpred_noFP_res.shape[-1]
            ):
                swap_mask_noFP = _resize_func(
                    swap_mask_noFP,
                    (outpred_noFP_res.shape[-2], outpred_noFP_res.shape[-1]),
                    is_mask=True,
                )

            # apply_dfl_xseg returns inverted masks (0=Face, 1=BG).
            # Multiply by (1 - mask) to keep the face and carve out background/obstacles.
            if swap_mask_noFP is not None and outpred_noFP_res is not None:
                swap_mask_noFP.mul_(1.0 - outpred_noFP_res)
            swap_mask.mul_(1.0 - img_mask_res)

            # 2. Update Core Stats Masks (Strictly for statistics/color/texture/auto-restore)
            mask_forcalc_res = t512_mask(mask_forcalc_256)
            mask_forcalc_dill_res = t512_mask(mask_forcalc_dill_256)

            # Re-invert XSeg core masks so 1 = Face, 0 = BG
            xseg_core = 1.0 - mask_forcalc_res
            xseg_core_dill = 1.0 - mask_forcalc_dill_res

            # Intersect XSeg core with core_stats_mask (border + pre-blur Occluder)
            calc_mask = core_stats_mask * xseg_core
            calc_mask_dill = core_stats_mask * xseg_core_dill
            mask_forcalc_512 = calc_mask.clone()
            xseg_applied = True

        def _apply_semantic_occlusion_gate_stage() -> None:
            nonlocal swap_mask, swap_mask_noFP, labels_orig_512
            nonlocal calc_mask, calc_mask_dill, mask_forcalc_512, semantic_gate_applied
            if semantic_gate_applied:
                return
            if not (
                parameters.get("SemanticOcclusionGateToggle", False)
                and (
                    parameters.get("OccluderEnableToggle", False)
                    or parameters.get("DFLXSegEnableToggle", False)
                )
            ):
                return
            try:
                fw = self.worker.function_worker
                compute_gate_fn = getattr(fw, "compute_semantic_occlusion_gate", None)
                gate_mask: torch.Tensor | None = None
                if callable(compute_gate_fn):
                    gate_res = compute_gate_fn(
                        mask_orig_face_512,
                        (int(swap_mask.shape[-2]), int(swap_mask.shape[-1])),
                        parameters,
                        control=control,
                        labels_orig=labels_orig_512,
                        device=swap_mask.device,
                        dtype=swap_mask.dtype,
                    )
                    if isinstance(gate_res, tuple) and len(gate_res) == 2:
                        gate_mask, labels_orig_512 = gate_res

                if isinstance(gate_mask, torch.Tensor):
                    swap_mask = swap_mask * gate_mask
                    if swap_mask_noFP is not None:
                        gate_for_nofp = (
                            _resize_func(
                                gate_mask,
                                (swap_mask_noFP.shape[-2], swap_mask_noFP.shape[-1]),
                                is_mask=True,
                            )
                            if gate_mask.shape[-2:] != swap_mask_noFP.shape[-2:]
                            else gate_mask
                        )
                        swap_mask_noFP.mul_(gate_for_nofp)

                    # Also constrain core stats masks so bare-skin occluders blocked
                    # by the semantic gate never pollute AutoColor / VGG / AutoRestorer.
                    gate_core_binary = (gate_mask > 0.5).float()
                    if gate_core_binary.shape[-2:] != calc_mask.shape[-2:]:
                        gate_core_binary = _resize_func(
                            gate_core_binary,
                            (calc_mask.shape[-2], calc_mask.shape[-1]),
                            is_mask=True,
                        )
                        gate_core_binary = (gate_core_binary > 0.5).float()
                    gated_calc = calc_mask * gate_core_binary
                    calc_mask = torch.where(
                        gated_calc.sum() >= 10.0, gated_calc, calc_mask
                    )
                    gated_calc_dill = calc_mask_dill * gate_core_binary
                    calc_mask_dill = torch.where(
                        gated_calc_dill.sum() >= 10.0, gated_calc_dill, calc_mask_dill
                    )
                    mask_forcalc_512 = calc_mask.clone()
                elif not callable(compute_gate_fn):
                    # Fallback for callers/mocks that only implement apply_semantic_occlusion_gate
                    swap_mask, labels_orig_512 = fw.apply_semantic_occlusion_gate(
                        swap_mask,
                        mask_orig_face_512,
                        parameters,
                        control=control,
                        labels_orig=labels_orig_512,
                    )
            except Exception as e:
                print(f"[WARN] Semantic occlusion gate skipped: {e}")
            semantic_gate_applied = True

        _blend_dst_fn = getattr(self.worker, "get_swapper_canonical_template", None)
        _frontal_dst_raw = (
            _blend_dst_fn(swapper_model) if callable(_blend_dst_fn) else None
        )
        frontal_blend_dst: np.ndarray | None = (
            _frontal_dst_raw.astype(np.float32, copy=True)
            if isinstance(_frontal_dst_raw, np.ndarray)
            and _frontal_dst_raw.shape == (5, 2)
            else None
        )
        _tform_dst = getattr(tform_original, "_swapper_template_dst", None)
        if isinstance(_tform_dst, np.ndarray) and _tform_dst.shape == (5, 2):
            swapper_blend_dst: np.ndarray | None = _tform_dst.astype(
                np.float32, copy=True
            )
        else:
            swapper_blend_dst = (
                frontal_blend_dst.copy() if frontal_blend_dst is not None else None
            )
        if crop_scale_matrix is not None:
            ones_blend: np.ndarray = np.ones((5, 1), dtype=np.float32)
            if swapper_blend_dst is not None:
                swapper_blend_dst = (
                    np.hstack([swapper_blend_dst, ones_blend]) @ crop_scale_matrix[:2].T
                ).astype(np.float32, copy=False)
            if frontal_blend_dst is not None:
                frontal_blend_dst = (
                    np.hstack([frontal_blend_dst, ones_blend]) @ crop_scale_matrix[:2].T
                ).astype(np.float32, copy=False)

        swap = torch.clamp(swap, 0.0, 255.0)
        geometry_modified = bool(apply_pre_swap_shaping)
        recast_applied = False
        geometry_version: int = 1 if geometry_modified else 0
        ref_geometry_version: int = geometry_version
        post_edit_redetected_kps: np.ndarray | None = None
        post_edit_redetected_version: int = -1

        def _resolve_post_edit_kps_5(
            cur_swap: torch.Tensor,
            *,
            include_recast: bool = False,
        ) -> np.ndarray | None:
            """Shared version-keyed 5-pt re-detection cache used by Denoiser and Restorers."""
            nonlocal post_edit_redetected_kps, post_edit_redetected_version
            active = (
                (geometry_modified or recast_applied)
                if include_recast
                else geometry_modified
            )
            if not active:
                return None
            req_version = ref_geometry_version if include_recast else geometry_version
            if post_edit_redetected_version < req_version:
                from app.helpers.miscellaneous import (
                    resolve_detector_input_size,
                    resolve_kps5_detector_mode,
                )

                post_edit_redetected_kps = None
                det_mode = resolve_kps5_detector_mode(control, bbox_only_fallback=None)
                if det_mode is not None:
                    try:
                        det_score = (
                            float(control.get("DetectorScoreSlider", 50)) / 100.0
                        )
                        det_size = resolve_detector_input_size(control, det_mode)
                        _, det_kpss_5, _ = self.worker.function_worker.run_detect(
                            cur_swap,
                            detect_mode=det_mode,
                            max_num=1,
                            score=det_score,
                            input_size=det_size,
                            use_landmark_detection=False,
                            bypass_bytetrack=True,
                            pad_frac=0.25,
                        )
                        if det_kpss_5 is not None and len(det_kpss_5) > 0:
                            cand_kps = np.asarray(det_kpss_5[0], dtype=np.float32)
                            if cand_kps.shape == (5, 2) and np.all(
                                np.isfinite(cand_kps)
                            ):
                                cur_h = int(cur_swap.shape[-2])
                                cur_w = int(cur_swap.shape[-1])
                                if (
                                    cur_h > 0
                                    and cur_w > 0
                                    and (cur_h != 512 or cur_w != 512)
                                ):
                                    cand_kps = cand_kps.copy()
                                    cand_kps[:, 0] = (cand_kps[:, 0] + 0.5) * (
                                        512.0 / float(cur_w)
                                    ) - 0.5
                                    cand_kps[:, 1] = (cand_kps[:, 1] + 0.5) * (
                                        512.0 / float(cur_h)
                                    ) - 0.5
                                post_edit_redetected_kps = cand_kps
                    except Exception:
                        post_edit_redetected_kps = None
                post_edit_redetected_version = ref_geometry_version
            return post_edit_redetected_kps

        def _resolve_denoiser_blend_dst(
            cur_swap: torch.Tensor,
        ) -> np.ndarray | None:
            redetected_kps = _resolve_post_edit_kps_5(cur_swap, include_recast=False)
            ffhq_kps = getattr(self.worker.models_processor, "FFHQ_kps", None)
            if ffhq_kps is None:
                from app.processors.models_data import FFHQ_KPS

                ffhq_kps = FFHQ_KPS
            candidates = (
                (redetected_kps, swapper_blend_dst, frontal_blend_dst)
                if geometry_modified
                else (swapper_blend_dst, frontal_blend_dst)
            )
            for cand_dst in candidates:
                if (
                    cand_dst is not None
                    and faceutil.estimate_safe_ffhq_similarity(cand_dst, ffhq_kps)
                    is not None
                ):
                    return cand_dst
            return None

        def _effective_crop_kps_5() -> np.ndarray:
            """Return post-edit re-detected 5-pt crop landmarks if already cached for this version."""
            if post_edit_redetected_kps is not None and (
                (
                    (geometry_modified or recast_applied)
                    and post_edit_redetected_version == ref_geometry_version
                )
                or (
                    geometry_modified
                    and post_edit_redetected_version >= geometry_version
                )
            ):
                return post_edit_redetected_kps
            return kps_ref

        def _call_restorer_with_shared_ref_cache(
            restorer_img: torch.Tensor,
            det_type: str,
            restorer_type: str,
            blend_val: float,
            fidelity_val: float,
            det_score: float,
            *,
            slot_id: int,
            osdface_timestep: int,
            osdface_latent_strength: float,
        ) -> torch.Tensor:
            cached_ref_kps: np.ndarray | None = None
            extra_kw: dict[str, Any] = {}
            needs_ref_redetect = geometry_modified or recast_applied
            if needs_ref_redetect and det_type == "Reference":
                cached_ref_kps = _resolve_post_edit_kps_5(
                    restorer_img, include_recast=True
                )
                # Negative cache: _resolve_post_edit_kps_5 already attempted detection
                # for this version; forward redetect_attempted=True so
                # FaceRestorers never re-runs run_detect on every pass/slot when None.
                extra_kw["redetect_attempted"] = True
            if cached_ref_kps is not None:
                extra_kw["cached_redetected_kps"] = cached_ref_kps
            try:
                return self.worker.function_worker.apply_facerestorer(
                    restorer_img,
                    det_type,
                    restorer_type,
                    blend_val,
                    fidelity_val,
                    det_score,
                    kps_ref,
                    slot_id=slot_id,
                    osdface_timestep=osdface_timestep,
                    osdface_latent_strength=osdface_latent_strength,
                    redetect_reference=needs_ref_redetect,
                    blend_dst=swapper_blend_dst,
                    **extra_kw,
                )
            except TypeError:
                return self.worker.function_worker.apply_facerestorer(
                    restorer_img,
                    det_type,
                    restorer_type,
                    blend_val,
                    fidelity_val,
                    det_score,
                    kps_ref,
                    slot_id=slot_id,
                    osdface_timestep=osdface_timestep,
                    osdface_latent_strength=osdface_latent_strength,
                    redetect_reference=needs_ref_redetect,
                    blend_dst=swapper_blend_dst,
                )

        # --- FACE EDITING (Beginning) ---
        # Expression Restorer beginning
        if (
            parameters["FaceExpressionEnableBothToggle"]
            and (
                parameters["FaceExpressionLipsToggle"]
                or parameters["FaceExpressionEyesToggle"]
                or parameters["FaceExpressionBrowsToggle"]
                or parameters["FaceExpressionGeneralToggle"]
                or parameters.get("FaceExpressionModeSelection", "Advanced")
                in ("Simple", "Recast")
            )
            and parameters["FaceExpressionBeforeTypeSelection"] == "Beginning"
        ):
            _expr_target_kps = _effective_crop_kps_5()
            if parameters.get("FaceExpressionModeSelection", "Advanced") == "Recast":
                swap = self.worker.function_worker.apply_perform_recast(
                    original_face_512,
                    swap,
                    cast(dict, parameters),
                    cast(dict, control),
                    driving_kps=kps_all_crop,
                    target_kps=_expr_target_kps,
                )
                recast_applied = True
                ref_geometry_version += 1
            else:
                swap = self.worker.function_worker.apply_face_expression_restorer(
                    original_face_512,
                    swap,
                    cast(dict, parameters),
                    cast(dict, control),
                    driving_kps=kps_all_crop,
                    target_kps=_expr_target_kps,
                )
                geometry_modified = True
                ref_geometry_version += 1
                geometry_version = ref_geometry_version

        # Face editor beginning
        if (
            parameters["FaceEditorEnableToggle"]
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters["FaceEditorBeforeTypeSelection"] == "Beginning"
        ):
            if swap.shape[-2:] != mask_orig_face_512.shape[-2:]:
                swap = _resize_func(
                    swap,
                    (mask_orig_face_512.shape[-2], mask_orig_face_512.shape[-1]),
                    is_mask=False,
                )
            editor_mask = (
                _resize_func(
                    swap_mask,
                    (swap.shape[-2], swap.shape[-1]),
                    is_mask=True,
                )
                if swap_mask.shape[-2:] != swap.shape[-2:]
                else swap_mask.clone()
            )
            swap = (
                torch.lerp(mask_orig_face_512.float(), swap.float(), editor_mask)
                .to(swap.dtype)
                .contiguous()
            )
            swap = self.worker.function_worker.swap_edit_face_core(
                swap, swap, parameters, control, target_kps=_effective_crop_kps_5()
            )
            geometry_modified = True
            ref_geometry_version += 1
            geometry_version = ref_geometry_version

        # --- Face Shaping (Beginning) ---
        if (
            parameters.get("FaceShapingEnableToggle", False)
            and not parameters.get("FaceShapingPreSwapToggle", False)
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters.get("FaceEditorBeforeTypeSelection", "Beginning")
            == "Beginning"
        ):
            swap = self.worker.function_worker.apply_face_shaping_gpu(
                swap, _effective_crop_kps_5(), parameters
            )
            geometry_modified = True
            ref_geometry_version += 1
            geometry_version = ref_geometry_version

        # First Denoiser pass - Before Restorers
        # Pre-compute target-only Occluder / XSeg masks once (cached via stage flags)
        # so the Before denoiser receives accurate face masks without duplicate runs.
        if control.get("DenoiserUNetEnableBeforeRestorersToggle", False):
            if parameters.get("OccluderEnableToggle", False):
                _apply_occluder_stage()
            xseg_needs_faceparser_mouth = bool(
                parameters.get("XSegExcludeInnerMouthToggle", False)
                or (
                    parameters.get("XSegMouthEnableToggle", False)
                    and (
                        parameters.get("DFLXSegSizeSlider", 0)
                        != parameters.get("DFLXSeg2SizeSlider", 0)
                        or parameters.get("OccluderXSegBlurSlider", 0)
                        != parameters.get("XSeg2BlurSlider", 0)
                    )
                )
            )
            if (
                parameters.get("DFLXSegEnableToggle", False)
                and not xseg_needs_faceparser_mouth
            ):
                _apply_xseg_stage()

            before_blend_mask = swap_mask * border_mask
            swap = self._apply_denoiser_pass(
                swap,
                control,
                "Before",
                kv_map,
                color_mask=mask_forcalc_512,
                blend_mask=before_blend_mask,
                blend_dst=_resolve_denoiser_blend_dst(swap),
            )

        # --- MOUTH ENHANCEMENT & ALIGNMENT (PRE-RESTORER) ---
        paste_after_restorer = parameters.get("MouthParserStretchAfterToggle", False)
        if not paste_after_restorer:
            mouth_overlay_pkg = None
            if hasattr(self.worker.function_worker, "get_mouth_overlay"):
                mouth_overlay_pkg = self.worker.function_worker.get_mouth_overlay(
                    swap, original_face_512, parameters
                )

            if mouth_overlay_pkg is not None:
                overlay_rgb, overlay_mask = mouth_overlay_pkg
                if overlay_rgb is not None and overlay_mask is not None:
                    if overlay_rgb.shape[-1] != swap.shape[-1]:
                        overlay_rgb = _resize_func(
                            overlay_rgb, (swap.shape[-2], swap.shape[-1]), is_mask=False
                        )
                        overlay_mask = _resize_func(
                            overlay_mask.unsqueeze(0),
                            (swap.shape[-2], swap.shape[-1]),
                            is_mask=True,
                        ).squeeze(0)
                    swap = swap * (1.0 - overlay_mask) + overlay_rgb * overlay_mask
                overlay_rgb = None
                overlay_mask = None
            mouth_overlay_pkg = None

        # --- RESTORATION 1 ---
        # FW-PERF-11: defer clone until we know it is needed (lazy snapshot)
        swap_original = None
        restorer1_blended = False
        restorer1_passes: int = int(parameters.get("FaceRestorerPassSlider", 1))
        if parameters["FaceRestorerEnableToggle"] and restorer1_passes > 0:
            # FW-PERF-11: clone only when the restorer will actually run
            swap_original = swap.clone()
            swap_restorecalc = swap.clone()
            for _ in range(restorer1_passes):
                swap_restorecalc = _call_restorer_with_shared_ref_cache(
                    swap_restorecalc,
                    parameters["FaceRestorerDetTypeSelection"],
                    parameters["FaceRestorerTypeSelection"],
                    parameters["FaceRestorerBlendSlider"],
                    parameters["FaceFidelityWeightDecimalSlider"],
                    control["DetectorScoreSlider"],
                    slot_id=1,
                    osdface_timestep=parameters.get("OSDFaceTimestepSlider", 399),
                    osdface_latent_strength=parameters.get(
                        "OSDFaceLatentStrengthDecimalSlider", 1.0
                    ),
                )
            # When manual blend is active (non-auto), blend immediately so downstream
            # FaceParser sees the actual blended face rather than the unblended 100% pass.
            if not parameters.get("FaceRestorerAutoEnableToggle", False):
                alpha_restorer = float(parameters["FaceRestorerBlendSlider"]) / 100.0
                swap = (
                    torch.lerp(
                        swap_original.float(),
                        swap_restorecalc.float(),
                        alpha_restorer,
                    )
                    .to(swap_restorecalc.dtype)
                    .contiguous()
                )
                swap_restorecalc = swap
                restorer1_blended = True
        else:
            swap_restorecalc = swap.clone()

        # Occluder (reuses result if already run before pre-restorer Denoiser)
        _apply_occluder_stage()

        # --- MASKS (Parser / CLIPs / Restore) ---
        face_parser_end = bool(parameters.get("FaceParserEndToggle", False))
        need_early_face_parser_mask = (
            bool(parameters.get("FaceParserEnableToggle", False))
            and not face_parser_end
        )
        need_early_xseg_mouth = bool(
            parameters.get("DFLXSegEnableToggle", False)
            and (
                (
                    parameters.get("XSegMouthEnableToggle", False)
                    and (
                        parameters.get("DFLXSegSizeSlider", 0)
                        != parameters.get("DFLXSeg2SizeSlider", 0)
                        or parameters.get("OccluderXSegBlurSlider", 0)
                        != parameters.get("XSeg2BlurSlider", 0)
                    )
                )
                or parameters.get("XSegExcludeInnerMouthToggle", False)
            )
        )
        need_early_texture_exclude = bool(
            parameters.get("TransferTextureEnableToggle", False)
            and parameters.get("ExcludeMaskEnableToggle", False)
        )
        need_any_parser = (
            need_early_face_parser_mask
            or need_early_xseg_mouth
            or need_early_texture_exclude
        )

        FaceParser_mask = None
        mouth_512 = None
        mouth_debug_512 = None
        mouth_debug_teeth_512 = None
        inner_mouth_protection_512 = None

        if need_any_parser:
            if face_parser_end:
                try:
                    out = self.worker.function_worker.process_masks_and_masks(
                        swap_restorecalc,
                        mask_orig_face_512,
                        parameters,
                        control,
                        labels_orig=labels_orig_512,
                        skip_face_parser_mask=True,
                    )
                except TypeError:
                    out = self.worker.function_worker.process_masks_and_masks(
                        swap_restorecalc, mask_orig_face_512, parameters, control
                    )
            else:
                out = self.worker.function_worker.process_masks_and_masks(
                    swap_restorecalc, mask_orig_face_512, parameters, control
                )
            if not face_parser_end:
                FaceParser_mask = out.get("FaceParser_mask", None)
            texture_exclude_512 = out.get("texture_mask", texture_exclude_512)
            if out.get("labels_orig", None) is not None:
                labels_orig_512 = out.get("labels_orig")
            mouth_512 = out.get("mouth", None)
            mouth_debug_512 = out.get("mouth_debug", None)
            mouth_debug_teeth_512 = out.get("mouth_debug_teeth", None)
            inner_mouth_protection_512 = out.get("inner_mouth_protection", None)
            out = None

        if FaceParser_mask is not None:
            if FaceParser_mask.shape[-1] != swap_mask.shape[-1]:
                FaceParser_mask = _resize_func(
                    FaceParser_mask,
                    (swap_mask.shape[-2], swap_mask.shape[-1]),
                    is_mask=True,
                )
            swap_mask.mul_(FaceParser_mask)

        # CLIPs
        if parameters.get("ClipEnableToggle", False):
            mask_clip = self.worker.function_worker.run_CLIPs(
                mask_orig_face_512,
                parameters["ClipText"],
                parameters["ClipAmountSlider"],
            )
            if mask_clip.shape[-1] != swap_mask.shape[-1]:
                mask_clip = _resize_func(
                    mask_clip, (swap_mask.shape[-2], swap_mask.shape[-1]), is_mask=True
                )
            swap_mask.mul_(mask_clip)
            if swap_mask_noFP is not None:
                if swap_mask_noFP.shape[-1] != mask_clip.shape[-1]:
                    swap_mask_noFP = _resize_func(
                        swap_mask_noFP,
                        (mask_clip.shape[-2], mask_clip.shape[-1]),
                        is_mask=True,
                    )
                swap_mask_noFP.mul_(mask_clip)

        # Restore Eyes/Mouth (anchor to unadjusted target geometry in unscaled crop space)
        if parameters.get("RestoreMouthEnableToggle", False) or parameters.get(
            "RestoreEyesEnableToggle", False
        ):
            M = cast(np.ndarray, tform_original.params)[0:2]
            ones_column = np.ones((geom_kps_5.shape[0], 1), dtype=np.float32)
            dst_kps_5 = np.hstack([geom_kps_5, ones_column]) @ M.T

            img_swap_mask = torch.ones(
                (1, 512, 512),
                dtype=torch.float32,
                device=self.worker.models_processor.device,
            )
            img_orig_mask = torch.zeros(
                (1, 512, 512),
                dtype=torch.float32,
                device=self.worker.models_processor.device,
            )

            if parameters.get("RestoreMouthEnableToggle", False):
                img_swap_mask = self.worker.function_worker.restore_mouth(
                    img_orig_mask,
                    img_swap_mask,
                    dst_kps_5,
                    parameters["RestoreMouthBlendAmountSlider"] / 100.0,
                    parameters["RestoreMouthFeatherBlendSlider"],
                    parameters["RestoreMouthSizeFactorSlider"] / 100.0,
                    parameters["RestoreXMouthRadiusFactorDecimalSlider"],
                    parameters["RestoreYMouthRadiusFactorDecimalSlider"],
                    parameters["RestoreXMouthOffsetSlider"],
                    parameters["RestoreYMouthOffsetSlider"],
                ).clamp(0, 1)

            if parameters.get("RestoreEyesEnableToggle", False):
                img_swap_mask = self.worker.function_worker.restore_eyes(
                    img_orig_mask,
                    img_swap_mask,
                    dst_kps_5,
                    parameters["RestoreEyesBlendAmountSlider"] / 100.0,
                    parameters["RestoreEyesFeatherBlendSlider"],
                    parameters["RestoreEyesSizeFactorDecimalSlider"],
                    parameters["RestoreXEyesRadiusFactorDecimalSlider"],
                    parameters["RestoreYEyesRadiusFactorDecimalSlider"],
                    parameters["RestoreXEyesOffsetSlider"],
                    parameters["RestoreYEyesOffsetSlider"],
                    parameters["RestoreEyesSpacingOffsetSlider"],
                ).clamp(0, 1)

            if parameters.get("RestoreEyesMouthBlurSlider", 0) > 0:
                b = parameters["RestoreEyesMouthBlurSlider"]
                k_size = int(b * 2 + 1)
                s_val = float((b + 1) * 0.2)
                img_swap_mask = faceutil.gaussian_blur_fast(
                    img_swap_mask, kernel_size=k_size, sigma=s_val
                )

            if img_swap_mask.shape[-1] != swap_mask.shape[-1]:
                mask_resized = _resize_func(
                    img_swap_mask,
                    (swap_mask.shape[-2], swap_mask.shape[-1]),
                    is_mask=True,
                )
            else:
                mask_resized = img_swap_mask
            swap_mask = swap_mask * mask_resized
            if swap_mask_noFP is not None:
                restore_for_nofp = (
                    _resize_func(
                        mask_resized,
                        (swap_mask_noFP.shape[-2], swap_mask_noFP.shape[-1]),
                        is_mask=True,
                    )
                    if mask_resized.shape[-2:] != swap_mask_noFP.shape[-2:]
                    else mask_resized
                )
                swap_mask_noFP.mul_(restore_for_nofp)

        # --- DFL XSeg ---
        if parameters.get("DFLXSegEnableToggle", False):
            _apply_xseg_stage(
                mouth_mask_512=mouth_512,
                inner_mouth_prot_512=inner_mouth_protection_512,
            )
        else:
            # If XSeg is off, DO NOT clone swap_mask (which has blurred edges).
            # Use the sharp core_stats_mask (border + pre-blur Occluder).
            calc_mask = core_stats_mask.clone()
            calc_mask_dill = core_stats_mask.clone()
            mask_forcalc_512 = core_stats_mask.clone()
        mask_orig_face_256 = None

        # Standalone Semantic Occlusion Gate (strictly independent of XSeg if/else):
        # blocks bare-skin occluders (shoulders, hands, arms) that can fool Occluder/XSeg,
        # reuses labels_orig_512, and updates swap_mask, swap_mask_noFP, and core stats masks.
        _apply_semantic_occlusion_gate_stage()

        # Initialize AutoColor mask based on the pure calculation mask
        mask_autocolor = calc_mask.clone()
        mask_autocolor = (mask_autocolor > 0.5).float()

        # Auto Restore (First Pass)
        if (
            parameters["FaceRestorerEnableToggle"]
            and restorer1_passes > 0
            and parameters["FaceRestorerAutoEnableToggle"]
        ):
            assert swap_original is not None, (
                "swap_original must be set when FaceRestorerEnableToggle is active"
            )
            alpha_restorer = float(parameters["FaceRestorerBlendSlider"]) / 100.0
            adjust_sharpness = float(parameters["FaceRestorerAutoSharpAdjustSlider"])
            scale_factor = round(tform.scale, 2)
            automasktoggle = parameters["FaceRestorerAutoMaskEnableToggle"]
            automaskadjust = parameters["FaceRestorerAutoSharpMaskAdjustDecimalSlider"]
            automaskblur = 3
            restore_mask = mask_forcalc_512

            alpha_auto, blur_value = self.face_restorer_auto(
                original_face_512,
                swap_original,
                swap_restorecalc,
                alpha_restorer,
                adjust_sharpness,
                scale_factor,
                debug,
                restore_mask,
                automasktoggle,
                automaskadjust,
                automaskblur,
            )

            if blur_value > 0:
                k_size = int(2 * blur_value + 1)
                s_val = float(blur_value * 0.1)
                swap = faceutil.gaussian_blur_fast(
                    swap_original, kernel_size=k_size, sigma=s_val
                )
                debug_info["Restore1"] = f": {-blur_value:.2f}"
            elif isinstance(alpha_auto, torch.Tensor):
                swap = swap_restorecalc * alpha_auto + swap_original * (1 - alpha_auto)
            elif alpha_auto != 0:
                swap = swap_restorecalc * alpha_auto + swap_original * (1 - alpha_auto)
                if debug:
                    debug_info["Restore1"] = f": {alpha_auto * 100:.2f}"
            else:
                swap = swap_original
                if debug:
                    debug_info["Restore1"] = f": {alpha_auto * 100:.2f}"
        elif (
            parameters["FaceRestorerEnableToggle"]
            and restorer1_passes > 0
            and not restorer1_blended
        ):
            assert swap_original is not None, (
                "swap_original must be set when FaceRestorerEnableToggle is active"
            )
            alpha_restorer = float(parameters["FaceRestorerBlendSlider"]) / 100.0
            swap = (
                torch.lerp(
                    swap_original.float(), swap_restorecalc.float(), alpha_restorer
                )
                .to(swap_restorecalc.dtype)
                .contiguous()
            )

        # Expression Restorer (After First)
        if (
            parameters["FaceExpressionEnableBothToggle"]
            and (
                parameters["FaceExpressionLipsToggle"]
                or parameters["FaceExpressionEyesToggle"]
                or parameters["FaceExpressionBrowsToggle"]
                or parameters["FaceExpressionGeneralToggle"]
                or parameters.get("FaceExpressionModeSelection", "Advanced")
                in ("Simple", "Recast")
            )
            and parameters["FaceExpressionBeforeTypeSelection"]
            == "After First Restorer"
        ):
            _expr_target_kps = _effective_crop_kps_5()
            if parameters.get("FaceExpressionModeSelection", "Advanced") == "Recast":
                swap = self.worker.function_worker.apply_perform_recast(
                    original_face_512,
                    swap,
                    cast(dict, parameters),
                    cast(dict, control),
                    driving_kps=kps_all_crop,
                    target_kps=_expr_target_kps,
                )
                recast_applied = True
                ref_geometry_version += 1
            else:
                swap = self.worker.function_worker.apply_face_expression_restorer(
                    original_face_512,
                    swap,
                    cast(dict, parameters),
                    cast(dict, control),
                    driving_kps=kps_all_crop,
                    target_kps=_expr_target_kps,
                )
                geometry_modified = True
                ref_geometry_version += 1
                geometry_version = ref_geometry_version

        # Face Editor (After First)
        if (
            parameters["FaceEditorEnableToggle"]
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters["FaceEditorBeforeTypeSelection"] == "After First Restorer"
        ):
            if swap.shape[-2:] != mask_orig_face_512.shape[-2:]:
                swap = _resize_func(
                    swap,
                    (mask_orig_face_512.shape[-2], mask_orig_face_512.shape[-1]),
                    is_mask=False,
                )
            editor_mask = (
                _resize_func(swap_mask, (swap.shape[-2], swap.shape[-1]), is_mask=True)
                if swap_mask.shape[-2:] != swap.shape[-2:]
                else swap_mask.clone()
            )
            swap = (
                torch.lerp(mask_orig_face_512.float(), swap.float(), editor_mask)
                .to(swap.dtype)
                .contiguous()
            )
            swap = self.worker.function_worker.swap_edit_face_core(
                swap,
                swap_restorecalc,
                parameters,
                control,
                target_kps=_effective_crop_kps_5(),
            )
            geometry_modified = True
            ref_geometry_version += 1
            geometry_version = ref_geometry_version
            if swap_mask_noFP is not None:
                if swap_mask_noFP.shape[-1] != swap.shape[-1]:
                    swap_mask = _resize_func(
                        swap_mask_noFP, (swap.shape[-2], swap.shape[-1]), is_mask=True
                    )
                else:
                    swap_mask = swap_mask_noFP.clone()

        # Release first-restorer backups no longer referenced downstream (MEM-07)
        swap_original = None
        swap_restorecalc = None

        # --- Face Shaping (After First Restorer) ---
        if (
            parameters.get("FaceShapingEnableToggle", False)
            and not parameters.get("FaceShapingPreSwapToggle", False)
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters.get("FaceEditorBeforeTypeSelection", "Beginning")
            == "After First Restorer"
        ):
            swap = self.worker.function_worker.apply_face_shaping_gpu(
                swap, _effective_crop_kps_5(), parameters
            )
            geometry_modified = True
            ref_geometry_version += 1
            geometry_version = ref_geometry_version

        # Second Denoiser pass - After First Restorer
        if control.get("DenoiserAfterFirstRestorerToggle", False):
            swap = self._apply_denoiser_pass(
                swap,
                control,
                "AfterFirst",
                kv_map,
                color_mask=mask_forcalc_512,
                blend_mask=swap_mask,
                blend_dst=_resolve_denoiser_blend_dst(swap),
            )

        # --- RESTORATION 2 ---
        # FW-QUAL-01/02: duplicated ~60-line block extracted to _apply_restorer_with_auto
        restorer2_passes: int = int(parameters.get("FaceRestorerPass2Slider", 1))
        if (
            parameters["FaceRestorerEnable2Toggle"]
            and not parameters["FaceRestorerEnable2EndToggle"]
            and restorer2_passes > 0
        ):
            swap_original2 = swap.clone()
            swap2 = swap.clone()
            for _ in range(restorer2_passes):
                swap2 = _call_restorer_with_shared_ref_cache(
                    swap2,
                    parameters["FaceRestorerDetType2Selection"],
                    parameters["FaceRestorerType2Selection"],
                    parameters["FaceRestorerBlend2Slider"],
                    parameters["FaceFidelityWeight2DecimalSlider"],
                    control["DetectorScoreSlider"],
                    slot_id=2,
                    osdface_timestep=parameters.get("OSDFaceTimestep2Slider", 399),
                    osdface_latent_strength=parameters.get(
                        "OSDFaceLatentStrength2DecimalSlider", 1.0
                    ),
                )
            swap = self._apply_restorer_with_auto(
                swap,
                swap2,
                swap_original2,
                original_face_512,
                mask_forcalc_512,
                parameters,
                tform.scale,
                debug,
                debug_info,
                slot_id=2,
            )

        # Expression (After Second)
        if (
            parameters["FaceExpressionEnableBothToggle"]
            and (
                parameters["FaceExpressionLipsToggle"]
                or parameters["FaceExpressionEyesToggle"]
                or parameters["FaceExpressionBrowsToggle"]
                or parameters["FaceExpressionGeneralToggle"]
                or parameters.get("FaceExpressionModeSelection", "Advanced")
                in ("Simple", "Recast")
            )
            and parameters["FaceExpressionBeforeTypeSelection"]
            == "After Second Restorer"
        ):
            _expr_target_kps = _effective_crop_kps_5()
            if parameters.get("FaceExpressionModeSelection", "Advanced") == "Recast":
                swap = self.worker.function_worker.apply_perform_recast(
                    original_face_512,
                    swap,
                    cast(dict, parameters),
                    cast(dict, control),
                    driving_kps=kps_all_crop,
                    target_kps=_expr_target_kps,
                )
                recast_applied = True
                ref_geometry_version += 1
            else:
                swap = self.worker.function_worker.apply_face_expression_restorer(
                    original_face_512,
                    swap,
                    cast(dict, parameters),
                    cast(dict, control),
                    driving_kps=kps_all_crop,
                    target_kps=_expr_target_kps,
                )
                geometry_modified = True
                ref_geometry_version += 1
                geometry_version = ref_geometry_version

        # Editor (After Second)
        if (
            parameters["FaceEditorEnableToggle"]
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters["FaceEditorBeforeTypeSelection"] == "After Second Restorer"
        ):
            if swap.shape[-2:] != mask_orig_face_512.shape[-2:]:
                swap = _resize_func(
                    swap,
                    (mask_orig_face_512.shape[-2], mask_orig_face_512.shape[-1]),
                    is_mask=False,
                )
            editor_mask = t512_mask(swap_mask).clone()
            swap = (
                torch.lerp(mask_orig_face_512.float(), swap.float(), editor_mask)
                .to(swap.dtype)
                .contiguous()
            )
            swap = self.worker.function_worker.swap_edit_face_core(
                swap, swap, parameters, control, target_kps=_effective_crop_kps_5()
            )
            geometry_modified = True
            ref_geometry_version += 1
            geometry_version = ref_geometry_version
            if swap_mask_noFP is not None:
                if swap_mask_noFP.shape[-1] != swap.shape[-1]:
                    swap_mask = _resize_func(
                        swap_mask_noFP, (swap.shape[-2], swap.shape[-1]), is_mask=True
                    )
                else:
                    swap_mask = swap_mask_noFP.clone()

        # --- Face Shaping (After Second Restorer) ---
        if (
            parameters.get("FaceShapingEnableToggle", False)
            and not parameters.get("FaceShapingPreSwapToggle", False)
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters.get("FaceEditorBeforeTypeSelection", "Beginning")
            == "After Second Restorer"
        ):
            swap = self.worker.function_worker.apply_face_shaping_gpu(
                swap, _effective_crop_kps_5(), parameters
            )
            geometry_modified = True
            ref_geometry_version += 1
            geometry_version = ref_geometry_version

        # --- AUTO COLOR (Mask 512) ---
        phase("AutoColor Transfer")
        # FW-QUAL-12: AutoColorEnableToggle runs here — BEFORE FaceParser mask is applied
        # to the global swap_mask (the EndingColorTransfer runs at the end, AFTER the
        # FaceParser end-pass and the final swap_mask re-calculation, so it operates on a
        # tighter mask that excludes eyes/mouth/hairline etc.).

        # Same-frame VR stereo color sync only: never apply cross-frame temporal EMA
        # (which caused unmasked background contamination and multi-frame scene-cut lag).
        original_face_for_color = original_face_512
        if (
            is_perspective_crop
            and parameters.get("AutoColorEnableToggle", False)
            and valid_t_e is not None
        ):
            _ema_key = valid_t_e.tobytes()
            _face_f = original_face_512.float()
            _non_black = _face_f.sum(dim=0, keepdim=True) > 1.0
            _mask_valid = (mask_autocolor > 0.5) & _non_black
            _mask_cnt = _mask_valid.float().sum()
            _nb_cnt = _non_black.float().sum()
            _w = torch.where(
                _mask_cnt >= 10.0,
                _mask_valid.float(),
                torch.where(
                    _nb_cnt >= 10.0,
                    _non_black.float(),
                    torch.ones_like(_non_black, dtype=torch.float32),
                ),
            )
            _w_sum = _w.sum().clamp_min(1.0)
            _curr_mean = (_face_f * _w).sum(dim=(1, 2), keepdim=True) / _w_sum
            _curr_var = ((_face_f - _curr_mean).pow(2) * _w).sum(
                dim=(1, 2), keepdim=True
            ) / _w_sum
            _curr_std = torch.sqrt(_curr_var.clamp_min(0.0)) + 1e-6

            _reuse_vr_ema = bool(parameters.get("_vr_reuse_color_stats_ema", False))
            if not _reuse_vr_ema:
                if not hasattr(self, "_vr_last_color_stats_ema"):
                    self._vr_last_color_stats_ema = {}
                self._vr_last_color_stats_ema[_ema_key] = (
                    _curr_mean.detach(),
                    _curr_std.detach(),
                )
            else:
                _local_vr_stats = getattr(self, "_vr_last_color_stats_ema", {}).get(
                    _ema_key
                )
                if _local_vr_stats is not None:
                    _ref_mean, _ref_std = _local_vr_stats
                    if _ref_mean.device != _curr_mean.device:
                        _ref_mean = _ref_mean.to(_curr_mean.device)
                        _ref_std = _ref_std.to(_curr_std.device)
                    _remapped = (
                        _face_f - _curr_mean
                    ) / _curr_std * _ref_std + _ref_mean
                    if original_face_512.dtype == torch.uint8:
                        _remapped = _remapped.round()
                    original_face_for_color = _remapped.clamp(0.0, 255.0).to(
                        original_face_512.dtype
                    )

        if parameters.get("AutoColorEnableToggle", False):
            if parameters["AutoColorTransferTypeSelection"] == "CDF Histogram":
                swap = faceutil.histogram_matching(
                    original_face_for_color,
                    swap,
                    parameters["AutoColorBlendAmountSlider"],
                )
            elif (
                parameters["AutoColorTransferTypeSelection"] == "CDF Histogram (Masked)"
            ):
                swap = faceutil.histogram_matching_withmask(
                    original_face_for_color,
                    swap,
                    mask_autocolor,
                    parameters["AutoColorBlendAmountSlider"],
                )
            elif parameters["AutoColorTransferTypeSelection"] == "Reinhard Transfer":
                swap = faceutil.apply_reinhard_color_transfer(
                    original_face_for_color,
                    swap,
                    parameters["AutoColorBlendAmountSlider"],
                )
            elif (
                parameters["AutoColorTransferTypeSelection"]
                == "Reinhard Transfer (Masked)"
            ):
                swap = faceutil.apply_reinhard_color_transfer(
                    original_face_for_color,
                    swap,
                    parameters["AutoColorBlendAmountSlider"],
                    mask_autocolor,
                )
            elif parameters["AutoColorTransferTypeSelection"] == "AdaIN (Core Masked)":
                swap = faceutil.apply_adain_color_transfer(
                    swap,
                    original_face_for_color,
                    swap_mask,
                    parameters["AutoColorBlendAmountSlider"],
                    calc_mask=mask_autocolor,
                )

        # --- TRANSFER TEXTURE ---
        phase("Transfer Texture")
        if parameters.get("TransferTextureEnableToggle", False):
            # 1. Ensure resolutions match target 512x512
            if swap.shape[-1] != 512:
                swap = t512_mask(swap)
                swap_mask = t512_mask(swap_mask)
                if swap_mask_noFP is not None:
                    swap_mask_noFP = t512_mask(swap_mask_noFP)

            mask_input_vgg = t128_mask(calc_mask.clone())
            mask_vgg_512 = torch.ones(
                (1, 512, 512),
                dtype=torch.float32,
                device=self.worker.models_processor.device,
            )
            upper_thresh = parameters["TextureUpperLimitSlider"] / 100.0

            # 2. VGG Mask Processing
            if parameters.get("ExcludeOriginalVGGMaskEnableToggle", False):
                # Fetch threshold values from UI
                thr = (
                    parameters["VGGMaskThresholdSlider"]
                    if parameters.get("ExcludeVGGMaskEnableToggle", False)
                    else 0
                )
                # Retrieve BOTH the thresholded mask and the raw normalized difference (Size: 128x128)
                mask_vgg_raw, diff_norm_texture_raw = (
                    self.worker.function_worker.apply_vgg_mask_simple(
                        swap,
                        original_face_512,
                        mask_input_vgg,
                        center_pct=thr,
                        softness_pct=100,
                        feature_layer="combo_relu3_3_relu3_1",
                        mode="smooth",
                    )
                )
                # Upscale to 512x512 IMMEDIATELY to prevent tensor mismatch
                mask_vgg_512 = t512_mask(mask_vgg_raw).clamp(0.0, 1.0)
                diff_norm_texture_512 = t512_mask(diff_norm_texture_raw).clamp(0.0, 1.0)

                # Fallback to the raw difference texture if manipulation is disabled (Restoring old behavior)
                if not parameters.get("ExcludeVGGMaskEnableToggle", False):
                    mask_vgg_512 = diff_norm_texture_512.clone()

                # Optional VGG specific blur
                if parameters.get("TextureBlendAmountSlider", 0) > 0:
                    b = parameters["TextureBlendAmountSlider"]
                    k_size = int(b * 2 + 1)
                    s_val = float((b + 1) * 0.2)
                    mask_vgg_512 = faceutil.gaussian_blur_fast(
                        mask_vgg_512.float(),
                        kernel_size=k_size,
                        sigma=s_val,
                    )

            # 3. Features Exclusion Logic (Eyes, Mouth, etc.)
            if parameters.get("ExcludeMaskEnableToggle", False):
                # texture_exclude_512: 1 means KEEP texture (skin), 0 means REMOVE texture (eyes/mouth)
                feature_mask = texture_exclude_512.clone().float()

                # Smooth symmetric feathering on excluded features before combining with VGG
                if parameters.get("ExcludeOriginalVGGMaskEnableToggle", False):
                    blur_val = parameters.get("FaceParserBlurTextureSlider", 0)
                    if blur_val > 0:
                        k_size = int(blur_val * 2 + 1)
                        s_val = float(max((blur_val + 1) * 0.2, 1e-6))
                        feature_mask = faceutil.gaussian_blur_fast(
                            feature_mask,
                            kernel_size=k_size,
                            sigma=s_val,
                        )

                # Combine VGG mask with the spatial FaceParser mask
                if parameters.get("ExcludeOriginalVGGMaskEnableToggle", False):
                    # Clamp upper limits to protect extreme highlights/differences
                    mask_vgg_512 = torch.where(
                        mask_vgg_512 >= upper_thresh, upper_thresh, mask_vgg_512
                    )

                mask_final_512 = (
                    torch.max(mask_vgg_512 * (1.0 - feature_mask), 1.0 - calc_mask_dill)
                ).clamp(0.0, 1.0)
            elif parameters.get("ExcludeOriginalVGGMaskEnableToggle", False):
                # Clamp upper limits to protect extreme highlights/differences
                mask_vgg_512 = torch.where(
                    mask_vgg_512 >= upper_thresh, upper_thresh, mask_vgg_512
                )
                # Protect background if no spatial exclusion is active
                mask_final_512 = torch.max(mask_vgg_512, 1.0 - calc_mask_dill).clamp(
                    0.0, 1.0
                )
            else:
                # Fallback to raw mask if everything is disabled
                mask_final_512 = (1.0 - mask_forcalc_512).clamp(0.0, 1.0)

            # FW-QUAL-03: dead-code block converted from triple-quoted string to comments.
            # 4. Final Mask Smoothing (Applied only ONCE at the end) — disabled / superseded
            # if parameters.get("FaceParserBlurTextureSlider", 0) > 0:
            #     orig_m = mask_final_512.clone()
            #     b_fp = parameters["FaceParserBlurTextureSlider"]
            #     kernel_size = int(b_fp * 2 + 1)
            #     gauss = v2.GaussianBlur(kernel_size, (b_fp + 1) * 0.2)
            #     mask_final_512 = gauss(mask_final_512.type(torch.float32))
            #     # Restore sharp inner boundaries while softening the gradients
            #     mask_final_512 = torch.max(mask_final_512, orig_m).clamp(0.0, 1.0)
            # 5. AutoColor Backup Logic
            if parameters.get("AutoColorEnableToggle", False):
                swap_texture_backup = swap.clone()
            else:
                swap_texture_backup = faceutil.apply_reinhard_color_transfer(
                    original_face_512, swap.clone(), 100, mask_autocolor
                )

            # 5. Gradient / Texture Generation Settings
            TransferTextureKernelSizeSlider = 12
            TransferTextureSigmaDecimalSlider = 4.00
            TransferTextureWeightSlider = 1
            TransferTexturePhiDecimalSlider = 9.7
            TransferTextureGammaDecimalSlider = 0.5

            if parameters.get("TransferTextureModeEnableToggle", False):
                TransferTextureLambdSlider = 8
                TransferTextureThetaSlider = 8
            else:
                TransferTextureLambdSlider = 2
                TransferTextureThetaSlider = 1

            clip_limit = (
                parameters["TransferTextureClipLimitDecimalSlider"]
                if parameters.get("TransferTextureClaheEnableToggle", False)
                else 0.0
            )
            alpha_clahe = parameters["TransferTextureAlphaClaheDecimalSlider"]
            grid_size = (4, 4)
            global_gamma = parameters["TransferTexturePreGammaDecimalSlider"]
            global_contrast = parameters["TransferTexturePreContrastDecimalSlider"]

            tex_orig_face_512 = mask_orig_face_512
            gradient_texture = self.gradient_magnitude(
                tex_orig_face_512,
                calc_mask_dill,
                TransferTextureKernelSizeSlider,
                TransferTextureWeightSlider,
                TransferTextureSigmaDecimalSlider,
                TransferTextureLambdSlider,
                TransferTextureGammaDecimalSlider,
                TransferTexturePhiDecimalSlider,
                TransferTextureThetaSlider,
                clip_limit,
                alpha_clahe,
                grid_size,
                global_gamma,
                global_contrast,
            )

            gradient_texture = faceutil.apply_reinhard_color_transfer(
                tex_orig_face_512, gradient_texture, 100, mask_autocolor
            )

            if parameters["FaceParserBlurTextureSlider"] > 0:
                orig = mask_final_512.clone()
                b_val = parameters["FaceParserBlurTextureSlider"]
                k_size = int(b_val * 2 + 1)
                s_val = float((b_val + 1) * 0.2)
                mask_final_512 = faceutil.gaussian_blur_fast(
                    mask_final_512.to(torch.float32),
                    kernel_size=k_size,
                    sigma=s_val,
                )
                mask_final_512 = torch.max(mask_final_512, orig).clamp(0.0, 1.0)

            # 6. Final Blending
            # alpha_t modulates the overall strength, w determines the per-pixel application map
            alpha_t = parameters["TransferTextureBlendAmountSlider"] / 100.0
            w = alpha_t * (1.0 - mask_final_512)
            w = w.clamp(0.0, 1.0)

            swap = (swap_texture_backup * (1.0 - w) + gradient_texture * w).clamp(
                0, 255
            )
            texture_mask_view = (1.0 - mask_final_512).clone()

        # --- DIFFERENCING ---
        phase("Differencing")
        if parameters.get("DifferencingEnableToggle", False):
            if swap.shape[-1] != 512:
                swap = t512_mask(swap)
                swap_mask = t512_mask(swap_mask)
                if swap_mask_noFP is not None:
                    swap_mask_noFP = t512_mask(swap_mask_noFP)

            diff_mask_128 = t128_mask(calc_mask.clone())
            swapped_face_resized = swap.clone()
            diff_orig_face_512 = mask_orig_face_512
            original_face_resized = diff_orig_face_512.clone()
            FeatureLayerTypeSelection = "combo_relu3_3_relu3_1"

            lower_thresh = parameters["DifferencingLowerLimitThreshSlider"] / 100.0
            upper_thresh = parameters["DifferencingUpperLimitThreshSlider"] / 100.0
            middle_value = parameters["DifferencingMiddleLimitValueSlider"] / 100.0
            upper_value = parameters["DifferencingUpperLimitValueSlider"] / 100.0

            mask_diff_128, diff_norm_texture = (
                self.worker.function_worker.apply_perceptual_diff_onnx(
                    swapped_face_resized,
                    original_face_resized,
                    diff_mask_128,
                    lower_thresh,
                    0,
                    upper_thresh,
                    upper_value,
                    middle_value,
                    FeatureLayerTypeSelection,
                    False,
                )
            )

            eps = 1e-6
            inv_lower = 1.0 / max(lower_thresh, eps)
            inv_mid = 1.0 / max((upper_thresh - lower_thresh), eps)
            inv_high = 1.0 / max((1.0 - upper_thresh), eps)

            res_low = diff_norm_texture * inv_lower * middle_value
            res_mid = middle_value + (diff_norm_texture - lower_thresh) * inv_mid * (
                upper_value - middle_value
            )
            res_high = upper_value + (diff_norm_texture - upper_thresh) * inv_high * (
                1.0 - upper_value
            )

            piece = torch.where(
                diff_norm_texture < lower_thresh,
                res_low,
                torch.where(diff_norm_texture > upper_thresh, res_high, res_mid),
            )
            mask512 = t512_mask(piece)

            if parameters.get("DifferencingBlendAmountSlider", 0) > 0:
                b = parameters["DifferencingBlendAmountSlider"]
                k_size = int(b * 2 + 1)
                s_val = float((b + 1) * 0.2)
                mask512 = faceutil.gaussian_blur_fast(
                    mask512.float(), kernel_size=k_size, sigma=s_val
                )

            mask512 = torch.max((mask512), 1 - calc_mask_dill).clamp_(0, 1)
            swap = (
                torch.lerp(diff_orig_face_512.float(), swap.float(), mask512)
                .clamp_(0, 255)
                .to(swap.dtype)
                .contiguous()
            )
            diff_mask = 1 - mask512.clone()

        # Face Editor (After Texture Transfer)
        if (
            parameters["FaceEditorEnableToggle"]
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters["FaceEditorBeforeTypeSelection"] == "After Texture Transfer"
        ):
            editor_mask = t512_mask(swap_mask).clone()
            if swap.shape[-1] != 512:
                swap = t512_mask(swap)

            swap = (
                torch.lerp(mask_orig_face_512.float(), swap.float(), editor_mask)
                .to(swap.dtype)
                .contiguous()
            )
            swap = self.worker.function_worker.swap_edit_face_core(
                swap, swap, parameters, control, target_kps=_effective_crop_kps_5()
            )
            geometry_modified = True
            ref_geometry_version += 1
            geometry_version = ref_geometry_version
            if swap_mask_noFP is not None:
                if swap_mask_noFP.shape[-1] != swap.shape[-1]:
                    swap_mask = _resize_func(
                        swap_mask_noFP, (swap.shape[-2], swap.shape[-1]), is_mask=True
                    )
                else:
                    swap_mask = swap_mask_noFP.clone()

        # --- Face Shaping (After Texture Transfer) ---
        if (
            parameters.get("FaceShapingEnableToggle", False)
            and not parameters.get("FaceShapingPreSwapToggle", False)
            and self.worker.local_control_state_from_feeder.get("edit_enabled", True)
            and parameters.get("FaceEditorBeforeTypeSelection", "Beginning")
            == "After Texture Transfer"
        ):
            swap = self.worker.function_worker.apply_face_shaping_gpu(
                swap, _effective_crop_kps_5(), parameters
            )
            geometry_modified = True
            ref_geometry_version += 1
            geometry_version = ref_geometry_version

        # --- COLOR CORRECTIONS ---
        phase("Color Adjustments")
        if parameters["ColorEnableToggle"]:
            _c_gamma = float(parameters["ColorGammaDecimalSlider"])
            _c_red = float(parameters["ColorRedSlider"])
            _c_green = float(parameters["ColorGreenSlider"])
            _c_blue = float(parameters["ColorBlueSlider"])
            _c_bright = float(parameters["ColorBrightnessDecimalSlider"])
            _c_contrast = float(parameters["ColorContrastDecimalSlider"])
            _c_sat = float(parameters["ColorSaturationDecimalSlider"])
            _c_sharp = float(parameters["ColorSharpnessDecimalSlider"])
            _c_hue = float(parameters["ColorHueDecimalSlider"])
            if (
                _c_gamma != 1.0
                or _c_red != 0.0
                or _c_green != 0.0
                or _c_blue != 0.0
                or _c_bright != 1.0
                or _c_contrast != 1.0
                or _c_sat != 1.0
                or _c_sharp != 1.0
                or _c_hue != 0.0
            ):
                # Apply only non-identity color transformations
                swap_adj = swap.to(torch.float32).clamp(min=0.0, max=255.0) / 255.0
                if _c_gamma != 1.0:
                    swap_adj = v2.functional.adjust_gamma(
                        swap_adj.unsqueeze(0), _c_gamma, 1.0
                    ).squeeze(0)
                if _c_red != 0.0 or _c_green != 0.0 or _c_blue != 0.0:
                    del_color = torch.tensor(
                        [_c_red / 255.0, _c_green / 255.0, _c_blue / 255.0],
                        dtype=torch.float32,
                        device=swap_adj.device,
                    ).view(3, 1, 1)
                    swap_adj = (swap_adj + del_color).clamp(0.0, 1.0)
                if _c_bright != 1.0:
                    swap_adj = v2.functional.adjust_brightness(swap_adj, _c_bright)
                if _c_contrast != 1.0:
                    swap_adj = v2.functional.adjust_contrast(swap_adj, _c_contrast)
                if _c_sat != 1.0:
                    swap_adj = v2.functional.adjust_saturation(swap_adj, _c_sat)
                if _c_sharp != 1.0:
                    swap_adj = v2.functional.adjust_sharpness(swap_adj, _c_sharp)
                if _c_hue != 0.0:
                    swap_adj = v2.functional.adjust_hue(swap_adj, _c_hue)

                swap_adj = swap_adj * 255.0
                if swap.dtype == torch.uint8:
                    swap_adj = swap_adj.round()
                swap = swap_adj.clamp(0.0, 255.0).to(swap.dtype).contiguous()

        # --- RESTORATION 2 (END) ---
        phase("Masks and Blending")
        # FW-QUAL-01/02: duplicated ~60-line block extracted to _apply_restorer_with_auto
        if (
            parameters["FaceRestorerEnable2Toggle"]
            and parameters["FaceRestorerEnable2EndToggle"]
            and restorer2_passes > 0
        ):
            swap_original2 = swap.clone()
            swap2 = swap.clone()
            for _ in range(restorer2_passes):
                swap2 = _call_restorer_with_shared_ref_cache(
                    swap2,
                    parameters["FaceRestorerDetType2Selection"],
                    parameters["FaceRestorerType2Selection"],
                    parameters["FaceRestorerBlend2Slider"],
                    parameters["FaceFidelityWeight2DecimalSlider"],
                    control["DetectorScoreSlider"],
                    slot_id=2,
                    osdface_timestep=parameters.get("OSDFaceTimestep2Slider", 399),
                    osdface_latent_strength=parameters.get(
                        "OSDFaceLatentStrength2DecimalSlider", 1.0
                    ),
                )
            swap = self._apply_restorer_with_auto(
                swap,
                swap2,
                swap_original2,
                original_face_512,
                mask_forcalc_512,
                parameters,
                tform.scale,
                debug,
                debug_info,
                slot_id=2,
            )

        # --- MOUTH ENHANCEMENT & ALIGNMENT (POST-RESTORER) ---
        if parameters.get("MouthParserStretchAfterToggle", False):
            mouth_overlay_pkg = None
            if hasattr(self.worker.function_worker, "get_mouth_overlay"):
                # 'swap' now contains the fully restored face
                mouth_overlay_pkg = self.worker.function_worker.get_mouth_overlay(
                    swap, original_face_512, parameters
                )
            if mouth_overlay_pkg is not None:
                overlay_rgb, overlay_mask = mouth_overlay_pkg
                if overlay_rgb is not None and overlay_mask is not None:
                    if overlay_rgb.shape[-1] != swap.shape[-1]:
                        overlay_rgb = _resize_func(
                            overlay_rgb, (swap.shape[-2], swap.shape[-1]), is_mask=False
                        )
                        overlay_mask = _resize_func(
                            overlay_mask.unsqueeze(0),
                            (swap.shape[-2], swap.shape[-1]),
                            is_mask=True,
                        ).squeeze(0)
                    swap = swap * (1.0 - overlay_mask) + overlay_rgb * overlay_mask
                overlay_rgb = None
                overlay_mask = None
            mouth_overlay_pkg = None

        # --- FACE PARSER (END) ---
        if parameters.get("FaceParserEnableToggle") and parameters.get(
            "FaceParserEndToggle"
        ):
            try:
                out = self.worker.function_worker.process_masks_and_masks(
                    swap,
                    mask_orig_face_512,
                    parameters,
                    control,
                    labels_orig=labels_orig_512,
                )
            except TypeError:
                out = self.worker.function_worker.process_masks_and_masks(
                    swap, mask_orig_face_512, parameters, control
                )
            FaceParser_mask = out.get("FaceParser_mask", None)
            if out.get("labels_orig", None) is not None:
                labels_orig_512 = out.get("labels_orig")
            mouth_debug_512 = out.get("mouth_debug", mouth_debug_512)
            mouth_debug_teeth_512 = out.get("mouth_debug_teeth", mouth_debug_teeth_512)
            out = None
            if FaceParser_mask is not None:
                if FaceParser_mask.shape[-2:] != swap_mask.shape[-2:]:
                    FaceParser_mask = _resize_func(
                        FaceParser_mask,
                        (swap_mask.shape[-2], swap_mask.shape[-1]),
                        is_mask=True,
                    )
                swap_mask.mul_(FaceParser_mask)

        # RECALCULATE FINAL CORE STATS MASK (For Ending Color Transfer)
        mask_autocolor_end = mask_forcalc_512.clone()
        # If FaceParser End pass was active, intersect it strictly to exclude eyes/mouth from stats
        if (
            parameters.get("FaceParserEnableToggle")
            and parameters.get("FaceParserEndToggle")
            and FaceParser_mask is not None
        ):
            # Create a hard binary mask from the soft parser mask to protect stats
            fp_core = (FaceParser_mask > 0.5).float()
            if fp_core.shape[-1] != mask_autocolor_end.shape[-1]:
                fp_core = _resize_func(
                    fp_core,
                    (mask_autocolor_end.shape[-2], mask_autocolor_end.shape[-1]),
                    is_mask=True,
                )
            mask_autocolor_end = mask_autocolor_end * fp_core
        # Ensure it is strictly binary
        mask_autocolor_end = (mask_autocolor_end > 0.5).float()

        # Release intermediate mask & second-restorer tensors no longer needed (MEM-07)
        original_face_for_color = None
        mask_vgg_512 = None
        mask_autocolor = None
        swap_texture_backup = None
        mask_final_512 = None
        calc_mask = None
        calc_mask_dill = None
        editor_mask = None
        swap_mask_noFP = None
        swap2 = None
        swap_original2 = None
        overlay_mask = None
        mask_forcalc_512 = None
        FaceParser_mask = None

        # AutoColor End (EndingColorTransfer)
        if parameters.get("EndingColorTransferEnableToggle", False):
            if parameters["EndingColorTransferTypeSelection"] == "CDF Histogram":
                swap = faceutil.histogram_matching(
                    original_face_512, swap, parameters["EndingColorBlendAmountSlider"]
                )
            elif (
                parameters["EndingColorTransferTypeSelection"]
                == "CDF Histogram (Masked)"
            ):
                swap = faceutil.histogram_matching_withmask(
                    original_face_512,
                    swap,
                    mask_autocolor_end,
                    parameters["EndingColorBlendAmountSlider"],
                )
            elif parameters["EndingColorTransferTypeSelection"] == "Reinhard Transfer":
                swap = faceutil.apply_reinhard_color_transfer(
                    original_face_512, swap, parameters["EndingColorBlendAmountSlider"]
                )
            elif (
                parameters["EndingColorTransferTypeSelection"]
                == "Reinhard Transfer (Masked)"
            ):
                swap = faceutil.apply_reinhard_color_transfer(
                    original_face_512,
                    swap,
                    parameters["EndingColorBlendAmountSlider"],
                    mask_autocolor_end,
                )
            elif (
                parameters["EndingColorTransferTypeSelection"] == "AdaIN (Core Masked)"
            ):
                swap = faceutil.apply_adain_color_transfer(
                    swap,
                    original_face_512,
                    swap_mask,
                    parameters["EndingColorBlendAmountSlider"],
                    calc_mask=mask_autocolor_end,
                )

        # Third denoiser pass - After all restorations, colour corrections and ending colour transfer.
        if control.get("DenoiserAfterRestorersToggle", False):
            # We use mask_autocolor_end here because it is the most strict mask available at the end of the pipeline
            swap = self._apply_denoiser_pass(
                swap,
                control,
                "After",
                kv_map,
                color_mask=mask_autocolor_end,
                blend_mask=swap_mask,
                blend_dst=_resolve_denoiser_blend_dst(swap),
            )

        # Release final pre-paste reference buffers no longer needed (MEM-07)
        original_face_512 = None
        mask_autocolor_end = None

        # Final blending (Global - Whole Face)
        if (
            parameters.get("FinalBlendAdjEnableToggle", False)
            and parameters.get("FinalBlendAmountSlider", 0) > 0
        ):
            final_blur_strength = parameters["FinalBlendAmountSlider"]
            k_size = int(2 * final_blur_strength + 1)
            s_val = float(max(final_blur_strength * 0.1, 1e-6))
            swap = faceutil.gaussian_blur_fast(swap, kernel_size=k_size, sigma=s_val)

        # --- FINALIZE SWAP MASK (Overall Blur -> Border Mask -> Hair Matting -> Neighbor Shield) ---
        # Finalized before Border Seam Blend so morphological seam detection includes
        # Border Mask, Hair Matting, and Close-Face Neighbor Shield boundaries.
        b_val = parameters["OverallMaskBlendAmountSlider"]
        k_size = int(b_val * 2 + 1)
        s_val = float((b_val + 1) * 0.2)
        swap_mask = faceutil.gaussian_blur_fast(
            swap_mask, kernel_size=k_size, sigma=s_val
        )

        if border_mask.shape[-1] != swap_mask.shape[-1]:
            border_mask = _resize_func(
                border_mask, (swap_mask.shape[-2], swap_mask.shape[-1]), is_mask=True
            )

        swap_mask = torch.mul(swap_mask, border_mask)

        if swap.shape[-1] != 512:
            swap = t512_mask(swap)
        if swap_mask.shape[-1] != 512:
            swap_mask = t512_mask(swap_mask)

        # Hair Matting (MODNet): keep the target's own hair out from under the
        # swapped face (or just soften the hairline band), right before seam blend
        # and composite multiply so every downstream blend sees the adjusted mask.
        if parameters.get("HairMattingEnableToggle", False):
            try:
                swap_mask = self.worker.function_worker.apply_hair_matting(
                    swap_mask,
                    mask_orig_face_512,
                    parameters,
                    labels_orig=labels_orig_512,
                )
            except Exception as e:
                print(f"[WARN] Hair matting skipped: {e}")
        labels_orig_512 = None

        # Close-face overlap protection: prevent FaceParser / XSeg masks from bleeding
        # onto an embracing or adjacent partner's face in the same aligned 512px crop.
        if neighbor_faces_kps5:
            neighbor_shield = build_neighbor_face_exclusion_mask(
                geom_kps_5,
                neighbor_faces_kps5,
                tform_original,
                mask_size=int(swap_mask.shape[-1]),
                device=swap_mask.device,
            )
            swap_mask = torch.mul(swap_mask, neighbor_shield)

        # Final blending (Border Seam Only via Morphological Gradient on finalized swap_mask)
        if (
            parameters.get("FinalBorderBlendEnableToggle", False)
            and parameters.get("FinalBorderBlendAmountSlider", 0) > 0
        ):
            border_blur_strength = int(parameters["FinalBorderBlendAmountSlider"])

            # Ensure kernel size is odd for spatial pooling and blurring
            kernel_size = int(2 * border_blur_strength + 1)
            padding = border_blur_strength
            sigma = float(max(border_blur_strength * 0.2, 1e-6))

            # 1. Create the blurred version of the swap tensor
            blurred_swap = faceutil.gaussian_blur_fast(
                swap, kernel_size=kernel_size, sigma=sigma
            )

            # 2. Calculate Morphological Gradient to isolate the finalized mask's transition seam.
            dilation = F.max_pool2d(
                swap_mask, kernel_size=kernel_size, stride=1, padding=padding
            )
            erosion = -F.max_pool2d(
                -swap_mask, kernel_size=kernel_size, stride=1, padding=padding
            )
            raw_border_band = dilation - erosion

            # 3. Soften the extracted border band so the blur effect fades smoothly
            smooth_border_mask = faceutil.gaussian_blur_fast(
                raw_border_band,
                kernel_size=kernel_size,
                sigma=sigma,
            ).clamp_(0.0, 1.0)

            # 4. Blend the blurred image strictly along the isolated morphological seam
            swap = (
                torch.lerp(swap.float(), blurred_swap.float(), smooth_border_mask)
                .to(swap.dtype)
                .contiguous()
            )

        # Iris Color: runs after EndingColorTransfer / DenoiserAfterRestorers (so sclera
        # reflects final scene lighting and auto-color cannot undo iris tinting) and before
        # JPEG / BlockShift / ColorNoise so the iris inherits matching artefacts & grain.
        # Always run FaceLandmark478 on the finalized post-swap crop so eyelids/irises
        # match the swapped pixels exactly (no EMA blink lag or target-vs-swap mismatch).
        if parameters.get("IrisColorEnableToggle", False) and (
            valid_s_e is not None
            or (swapper_model == "DeepFaceLive (DFM)" and dfm_model_name)
        ):
            from app.processors import iris_color

            phase("Iris Color")
            swap = iris_color.apply(
                swap,
                parameters,
                self.worker,
            )

        # Artefacts: Jpeg
        phase("Masks and Blending")
        if parameters["JPEGCompressionEnableToggle"]:
            jpeg_q = int(parameters["JPEGCompressionAmountSlider"])
            if jpeg_q != 100:
                s = float(tform.scale)
                gamma = 0.60
                strength = 0.80
                q_min = 14
                q_max = 100

                jpeg_q_eff = faceutil._map_jpeg_quality(
                    base_q=jpeg_q,
                    face_scale=s,
                    gamma=gamma,
                    strength=strength,
                    q_min=q_min,
                    q_max=q_max,
                )
                if debug:
                    debug_info["JPEG Quality"] = f"{jpeg_q_eff}"

                # FW-BUG-14: renamed swap2 -> swap_jpeg in JPEG block
                swap_jpeg = faceutil.jpegBlur(swap, jpeg_q_eff)
                blend = parameters["JPEGCompressionBlendSlider"] / 100.0
                swap = (
                    torch.lerp(swap.float(), swap_jpeg.float(), blend)
                    .to(swap.dtype)
                    .contiguous()
                )

        # Artefacts: BlockShift
        if parameters["BlockShiftEnableToggle"]:
            base_quality = parameters["BlockShiftAmountSlider"]
            max_px = parameters["BlockShiftMaxAmountSlider"]

            # FW-BUG-14: renamed swap2 -> swap_blockshift in BlockShift block
            swap_blockshift = self.apply_block_shift_gpu_jitter(
                swap,
                block_size=base_quality,
                max_amount_pixels=float(max_px),
                seed=1337,
            )

            block_shift_blend = parameters["BlockShiftBlendAmountSlider"] / 100.0
            swap = (
                torch.lerp(swap.float(), swap_blockshift.float(), block_shift_blend)
                .to(swap.dtype)
                .contiguous()
            )

        if parameters["ColorNoiseDecimalSlider"] > 0:
            swap = swap.to(torch.float32)
            noise = (
                (torch.rand_like(swap, dtype=torch.float32) - 0.5)
                * 2
                * parameters["ColorNoiseDecimalSlider"]
            )
            swap = torch.clamp(swap + noise, 0.0, 255.0)

        if is_perspective_crop:
            # VR-F3e: draw AutoMouth debug contours directly on the 512x512 swap
            # before returning so VR perspective crops show mouth/teeth outlines.
            if parameters.get("AutoMouthShowDebugOutlineToggle", False):
                for _mask_512, _color in [
                    (mouth_debug_512, [0, 255, 0]),
                    (mouth_debug_teeth_512, [0, 255, 255]),
                ]:
                    if _mask_512 is not None:
                        _mf = _mask_512.float()
                        if _mf.ndim == 3:
                            _mf = _mf.squeeze(0)
                        if _mf.shape[-2:] != swap.shape[-2:]:
                            _mf = _resize_func(
                                _mf.unsqueeze(0),
                                (swap.shape[-2], swap.shape[-1]),
                                is_mask=True,
                            ).squeeze(0)
                        _bin = (_mf > 0.5).float().unsqueeze(0).unsqueeze(0)
                        _edge = (
                            F.max_pool2d(_bin, kernel_size=3, stride=1, padding=1)
                            - (-F.max_pool2d(-_bin, kernel_size=3, stride=1, padding=1))
                        ).squeeze(0).squeeze(0) > 0.0
                        swap = swap.clone()
                        swap[0][_edge] = _color[0]
                        swap[1][_edge] = _color[1]
                        swap[2][_edge] = _color[2]

            # VR-F3a: when Face Mask view is active, return the requested diagnostic
            # mask (swap_mask / diff / texture / FaceEditor override) as the 3rd element
            # while keeping the real paste-back swap_mask in the 2nd element so viewing
            # diff/texture/editor masks never corrupts VR crop compositing.
            _persp_diag_mask = None
            if self.worker.is_view_face_mask:
                mask_show_type = parameters.get("MaskShowSelection", "swap_mask")
                if mask_show_type == "swap_mask":
                    _persp_diag_mask = swap_mask
                elif mask_show_type == "diff":
                    _persp_diag_mask = diff_mask
                elif mask_show_type == "texture":
                    _persp_diag_mask = texture_mask_view
                if _persp_diag_mask is not None and _persp_diag_mask.shape[-1] != 512:
                    _persp_diag_mask = t512_mask(_persp_diag_mask)
            return swap, swap_mask, _persp_diag_mask

        _untransform_interp = getattr(
            self.worker, "interpolation_Untransform", v2.InterpolationMode.BILINEAR
        )
        if _untransform_interp == v2.InterpolationMode.NEAREST:
            untransform_mode = "nearest"
        elif _untransform_interp == v2.InterpolationMode.BICUBIC:
            untransform_mode = "bicubic"
        else:
            untransform_mode = "bilinear"

        _alphaface_shrink = alphaface_scale_val < 1.0
        _separate_mask_warp = _alphaface_shrink or (untransform_mode == "bicubic")
        if not _separate_mask_warp:
            swap = torch.mul(swap, swap_mask)

        # --- VIEW MODES ---
        original_face_512_clone = (
            mask_orig_face_512.clone().type(torch.uint8).permute(1, 2, 0)
            if self.worker.is_view_face_compare
            else None
        )

        swap_mask_clone = None
        if self.worker.is_view_face_mask:
            mask_show_type = parameters.get("MaskShowSelection", "swap_mask")
            if mask_show_type == "swap_mask":
                swap_mask_clone = swap_mask.clone()
            elif mask_show_type == "diff":
                swap_mask_clone = diff_mask.clone()
            elif mask_show_type == "texture":
                swap_mask_clone = texture_mask_view.clone()

            if swap_mask_clone is not None:
                if swap_mask_clone.shape[-1] != 512:
                    swap_mask_clone = t512_mask(swap_mask_clone)
                swap_mask_clone = (
                    torch.sub(1.0, swap_mask_clone.clamp(0.0, 1.0))
                    .mul(255.0)
                    .clamp(0.0, 255.0)
                )
                swap_mask_clone = (
                    torch.cat((swap_mask_clone,) * 3, 0)
                    .permute(1, 2, 0)
                    .type(torch.uint8)
                )

        # --- OPTIMIZED LOCALIZED ROI UNTRANSFORM (PASTE BACK) USING KORNIA ---
        phase("Paste Back")
        # Warps and blends strictly within the tight face bounding box in the target frame,
        # avoiding full-frame float32 allocations (~450 MB per face on 4K) while preserving
        # exact pixel equivalence.
        M_inv_unscaled_np = cast(np.ndarray, tform_original.inverse.params)
        M_inv_swap_np = M_inv_unscaled_np

        if alphaface_scale_val != 1.0:
            # Scale the paste-back matrix to physically resize the canonically-generated AlphaFace
            # without distorting the model's strict internal UNet priors.
            scale_matrix = np.array(
                [
                    [alphaface_scale_val, 0.0, 256.0 * (1.0 - alphaface_scale_val)],
                    [0.0, alphaface_scale_val, 256.0 * (1.0 - alphaface_scale_val)],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            M_inv_swap_np = M_inv_unscaled_np @ scale_matrix

        # When shrinking AlphaFace (< 1.0), keep ROI and swap_mask at 100% unscaled bounds
        # so the mask covers the entire original head contour while the scaled swap pulls
        # surrounding hair/neck/background inward to fill the void cleanly.
        M_inv_roi_np = M_inv_unscaled_np if _alphaface_shrink else M_inv_swap_np
        paste_roi = faceutil.compute_inverse_paste_roi(
            M_inv_roi_np,
            int(swap.shape[1]),
            int(swap.shape[2]),
            int(img.shape[1]),
            int(img.shape[2]),
            pad=2,
        )
        if paste_roi is None:
            return img, original_face_512_clone, swap_mask_clone

        rx1, ry1, rx2, ry2, M_inv_local = paste_roi
        roi_dsize = (ry2 - ry1, rx2 - rx1)

        img_roi = img[:, ry1:ry2, rx1:rx2]
        if _separate_mask_warp:
            if _alphaface_shrink:
                M_inv_swap_local = np.asarray(
                    M_inv_swap_np[:2, :], dtype=np.float32
                ).copy()
                M_inv_swap_local[0, 2] -= float(rx1)
                M_inv_swap_local[1, 2] -= float(ry1)
            else:
                M_inv_swap_local = M_inv_local
            swap_roi = faceutil.warp_affine_fast(
                swap.float(),
                M_inv_swap_local,
                dsize=roi_dsize,
                mode=untransform_mode,
                padding_mode="border",
                align_corners=True,
            ).clamp_(0.0, 255.0)
            swap_mask_roi = faceutil.warp_affine_fast(
                swap_mask.float(),
                M_inv_local,
                dsize=roi_dsize,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).clamp_(0.0, 1.0)
            blended_roi = (
                (swap_roi * swap_mask_roi + (img_roi.float() * (1.0 - swap_mask_roi)))
                .round_()
                .clamp_(0, 255)
                .type(torch.uint8)
            )
        else:
            # Pack [swap, swap_mask] into a single 4-channel affine warp (halves grid_sample launches)
            packed_roi = faceutil.warp_affine_fast(
                torch.cat((swap.float(), swap_mask.float()), dim=0),
                M_inv_local,
                dsize=roi_dsize,
                mode=untransform_mode,
                padding_mode="zeros",
                align_corners=True,
            )
            swap_roi = packed_roi[:3]
            swap_mask_roi = packed_roi[3:4]
            blended_roi = (
                (swap_roi + (img_roi.float() * (1.0 - swap_mask_roi)))
                .round_()
                .clamp_(0, 255)
                .type(torch.uint8)
            )
        img[:, ry1:ry2, rx1:rx2] = blended_roi

        # --- DEBUG: Draw mouth-region contours on localized ROI ---
        # Colors: mouth(11+12+13)=green, teeth-keep=cyan.
        if parameters.get("AutoMouthShowDebugOutlineToggle", False):
            for _mask_512, _color in [
                (mouth_debug_512, [0, 255, 0]),
                (mouth_debug_teeth_512, [0, 255, 255]),
            ]:
                if _mask_512 is not None:
                    _mf = faceutil.warp_affine_fast(
                        _mask_512.unsqueeze(0).float(),
                        M_inv_local,
                        dsize=roi_dsize,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    ).squeeze(0)
                    _bin = (_mf > 0.5).float().unsqueeze(0).unsqueeze(0)
                    _edge = (
                        F.max_pool2d(_bin, kernel_size=3, stride=1, padding=1)
                        - (-F.max_pool2d(-_bin, kernel_size=3, stride=1, padding=1))
                    ).squeeze(0).squeeze(0) > 0.0
                    roi_view = img[:, ry1:ry2, rx1:rx2]
                    roi_view[0][_edge], roi_view[1][_edge], roi_view[2][_edge] = (
                        _color[0],
                        _color[1],
                        _color[2],
                    )

        return img, original_face_512_clone, swap_mask_clone

    @torch.no_grad()
    def gradient_magnitude(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        kernel_size: int,
        weighting_strength: float,
        sigma: float,
        lambd: float,
        gamma: float,
        psi: float,
        theta_count: int,
        clip_limit: float,
        alpha_clahe: float,
        grid_size: tuple[int, int],
        global_gamma: float,
        global_contrast: float,
    ) -> torch.Tensor:
        """
        Calculates the weighted Gabor magnitude for texture transfer.

        Args:
            image: Tensor [C, H, W] in [0..255]
            mask:  Tensor [C, H, W] (0/1)
        Returns:
            Tensor [C, H, W] – weighted Gabor magnitude
        """

        C, H, W = image.shape
        image = image.float() / 255.0
        mask = mask.bool()

        # 1) Global Gamma & Contrast
        if global_gamma != 1.0:
            image = image.pow(global_gamma)
        if global_contrast != 1.0:
            m_gc = image.mean((1, 2), keepdim=True)
            image = (image - m_gc) * global_contrast + m_gc

        # 2) CLAHE in L-channel (with alpha_clahe blending)
        if clip_limit > 0.0:
            image = image.unsqueeze(0).clamp(0, 1)  # [1,3,H,W]
            mask_b3 = mask.unsqueeze(0)  # [1,3,H,W]

            lab = kc.rgb_to_lab(image)  # [1,3,H,W]
            L = lab[:, 0:1, :, :] / 100.0  # [1,1,H,W]

            mb = mask_b3[:, 0:1, :, :]  # [1,1,H,W]
            area_l = mb.sum((2, 3), keepdim=True).clamp(min=1)
            mean_l = (L * mb).sum((2, 3), keepdim=True) / area_l
            Lf = torch.where(mb, L, mean_l)
            Leq = ke.equalize_clahe(
                Lf,
                clip_limit=clip_limit,
                grid_size=grid_size,
                slow_and_differentiable=False,
            ).clamp(0, 1)
            L_blend = alpha_clahe * Leq + (1 - alpha_clahe) * L
            Lnew = torch.where(mb, L_blend, L)

            lab_eq = torch.cat([Lnew * 100.0, lab[:, 1:, :, :]], dim=1)  # [1,3,H,W]
            x_eq = kc.lab_to_rgb(lab_eq)
            image = x_eq.squeeze(0)

        # 3) Gabor Filter setup
        kernel_size = max(1, 2 * kernel_size - 1)
        theta_key: tuple[str] | tuple[str, int]
        if theta_count == 10:
            theta_values = torch.tensor([math.pi / 4], device=image.device)
            theta_key = ("pi_over_4",)
        else:
            theta_values = torch.linspace(
                0, math.pi, theta_count + 1, device=image.device
            )[:-1]
            theta_key = ("linspace", int(theta_count))

        # 4) Single Gabor Filter call
        magnitude = self.apply_gabor_filter_torch(
            image,
            kernel_size,
            sigma,
            lambd,
            gamma,
            psi,
            theta_values,
            theta_key=theta_key,
        )  # [C, H, W]

        # 5) Invert
        max_mv = magnitude.amax((1, 2), keepdim=True)
        inverted = max_mv - magnitude  # [C, H, W]

        # 6) Weighting
        if weighting_strength > 0:
            img_m = image * mask
            weighted = inverted * (
                (1 - weighting_strength) + weighting_strength * img_m
            )
        else:
            weighted = inverted

        return weighted * 255  # [C, H, W]

    def apply_gabor_filter_torch(
        self,
        image,
        kernel_size,
        sigma,
        lambd,
        gamma,
        psi,
        theta_values,
        theta_key=None,
    ):
        """
        Applies Gabor filter bank to image.

        Args:
            image: Tensor [C, H, W]
            theta_values: Tensor [N]
            theta_key: Optional hashable key disambiguating orientation angles
                without forcing a GPU->CPU sync.
        Returns:
            Tensor [C, H, W]
        """
        C, H, W = image.shape
        image = image.unsqueeze(0)  # → [1, C, H, W]

        N = theta_values.shape[0]
        if theta_key is None:
            theta_key = tuple(
                round(float(x), 6) for x in theta_values.detach().cpu().tolist()
            )

        kernels = self.get_gabor_kernels(
            kernel_size,
            sigma,
            lambd,
            gamma,
            psi,
            theta_values,
            image.device,
            theta_key=theta_key,
        )  # [N, 1, k, k]

        # N-M02 / FW-PERF-06: key expanded Gabor kernels by full params + orientations + device
        expand_cache_key = (
            int(kernel_size),
            float(sigma),
            float(lambd),
            float(gamma),
            float(psi),
            int(N),
            theta_key,
            int(C),
            str(image.device),
        )

        if expand_cache_key not in self._gabor_kernels_expanded_cache:
            MAX_GABOR_EXPANDED_CACHE = 16
            if len(self._gabor_kernels_expanded_cache) >= MAX_GABOR_EXPANDED_CACHE:
                self._gabor_kernels_expanded_cache.popitem(last=False)
            self._gabor_kernels_expanded_cache[expand_cache_key] = kernels.repeat(
                C, 1, 1, 1
            )
        else:
            self._gabor_kernels_expanded_cache.move_to_end(expand_cache_key)

        weight = self._gabor_kernels_expanded_cache[expand_cache_key]
        out = F.conv2d(
            image,  # [1, C, H, W]
            weight,
            padding=kernel_size // 2,
            groups=C,  # each channel group gets N filters
        )  # out: [1, C*N, H, W]

        # reshape to [C, N, H, W] and take max across N orientations -> [C, H, W]:
        out = out.squeeze(0).view(C, N, H, W)
        magnitudes = out.amax(dim=1)
        return magnitudes

    def get_gabor_kernels(
        self,
        kernel_size,
        sigma,
        lambd,
        gamma,
        psi,
        theta_values,
        device,
        theta_key=None,
    ):
        """
        Returns: Tensor [N, 1, k, k]

        FW-QUAL-3: Kernels are cached by parameter tuple (including orientations)
        so they are only rebuilt when the parameters actually change.
        """
        N = theta_values.shape[0]
        if theta_key is None:
            theta_key = tuple(
                round(float(x), 6) for x in theta_values.detach().cpu().tolist()
            )
        cache_key = (
            int(kernel_size),
            float(sigma),
            float(lambd),
            float(gamma),
            float(psi),
            int(N),
            theta_key,
            str(device),
        )
        cached = self._gabor_kernels_cache.get(cache_key)
        if cached is not None:
            self._gabor_kernels_cache.move_to_end(cache_key)
            return cached

        half = kernel_size // 2
        y, x = torch.meshgrid(
            torch.linspace(-half, half, kernel_size, device=device),
            torch.linspace(-half, half, kernel_size, device=device),
            indexing="ij",
        )

        kernels = []
        for theta in theta_values:
            x_theta = x * torch.cos(theta) + y * torch.sin(theta)
            y_theta = -x * torch.sin(theta) + y * torch.cos(theta)

            gb = torch.exp(-0.5 * (x_theta**2 + (gamma**2) * y_theta**2) / sigma**2)
            gb *= torch.cos(2 * math.pi * x_theta / lambd + psi)
            kernels.append(gb)

        result = torch.stack(kernels).unsqueeze(1)  # → [N, 1, k, k]
        # FW-MEM-01: evict oldest entry if cache exceeds limit
        MAX_GABOR_CACHE = 32
        if len(self._gabor_kernels_cache) >= MAX_GABOR_CACHE:
            self._gabor_kernels_cache.popitem(last=False)
        self._gabor_kernels_cache[cache_key] = result
        return result

    def face_restorer_auto(
        self,
        original_face_512,  # [3,H,W], float in [0..255]
        swap_original,  # [3,H,W]
        swap,  # [3,H,W]
        alpha,  # initial scalar alpha (ignored; we binary search below)
        adjust_sharpness,
        scale_factor,
        debug,
        swap_mask,
        alpha_map_enable: bool = False,
        alpha_map_strength: float = 0.5,
        alpha_map_blur: int = 7,
    ):
        """Auto-Restorer: Blends between restored and original image based on sharpness."""
        # Linearity optimization: Laplacian & Sobel convolutions are linear operators,
        # so conv(alpha * swap + (1 - alpha) * swap_original) == alpha * conv(swap) + (1 - alpha) * conv(swap_original).
        # Compute all 3 inputs' [L, Gx, Gy] in ONE batched conv2d call instead of 3*N convs.
        _tenengrad_thresh = 0.05
        _comb_weight = 0.5

        gray_swap_orig = (
            (swap_original.float() / 255.0).mean(dim=0, keepdim=True).unsqueeze(0)
        )
        target_hw = gray_swap_orig.shape[-2:]
        target_dev = gray_swap_orig.device
        target_dtype = gray_swap_orig.dtype

        gray_orig_face = (
            (original_face_512.to(device=target_dev, dtype=target_dtype) / 255.0)
            .mean(dim=0, keepdim=True)
            .unsqueeze(0)
        )
        if gray_orig_face.shape[-2:] != target_hw:
            gray_orig_face = F.interpolate(
                gray_orig_face,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )

        gray_swap = (
            (swap.to(device=target_dev, dtype=target_dtype) / 255.0)
            .mean(dim=0, keepdim=True)
            .unsqueeze(0)
        )
        if gray_swap.shape[-2:] != target_hw:
            gray_swap = F.interpolate(
                gray_swap,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )

        k_fused = self.kernel_lap_sobel.to(device=target_dev, dtype=target_dtype)
        feats = F.conv2d(
            torch.cat([gray_orig_face, gray_swap_orig, gray_swap], dim=0),
            k_fused,
            padding=1,
        )
        f_orig_face, f_swap_orig, f_swap = feats[0], feats[1], feats[2]

        m_sharp: torch.Tensor | None = None
        m_sum: torch.Tensor | None = None
        if swap_mask is not None and isinstance(swap_mask, torch.Tensor):
            m_tmp = swap_mask.to(device=f_orig_face.device, dtype=f_orig_face.dtype)
            if m_tmp.dim() == 2:
                m_tmp = m_tmp.unsqueeze(0).unsqueeze(0)
            elif m_tmp.dim() == 3:
                m_tmp = m_tmp.unsqueeze(0)
            if m_tmp.shape[-2:] != f_orig_face.shape[-2:]:
                m_tmp = F.interpolate(
                    m_tmp,
                    size=f_orig_face.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            m_bin_4d = (m_tmp[:, 0:1] > 0.5).to(dtype=f_orig_face.dtype)
            # Erode by 1 px so the 3x3 Laplacian/Sobel stencil never reads outside-mask contrast.
            m_eroded = (
                1.0 - F.max_pool2d(1.0 - m_bin_4d, kernel_size=3, stride=1, padding=1)
            )[0, 0]
            m_eroded_sum = m_eroded.sum()
            if float(m_eroded_sum.item()) >= 16.0:
                m_sharp = m_eroded
                m_sum = m_eroded_sum
            else:
                m_bin = m_bin_4d[0, 0]
                m_bin_sum = m_bin.sum()
                if float(m_bin_sum.item()) >= 16.0:
                    m_sharp = m_bin
                    m_sum = m_bin_sum

        def _combined_from_lg(
            L: torch.Tensor, Gx: torch.Tensor, Gy: torch.Tensor
        ) -> float:
            if m_sharp is not None and m_sum is not None and m_sharp.shape == L.shape:
                mean_l = (L * m_sharp).sum() / m_sum
                var_lap = ((L.pow(2) * m_sharp).sum() / m_sum - mean_l.pow(2)).clamp(
                    min=0.0
                )
                ttengrad = (
                    ((Gx.pow(2) + Gy.pow(2)).sqrt() > _tenengrad_thresh).to(L.dtype)
                    * m_sharp
                ).sum() / m_sum
            else:
                var_lap = (L.pow(2).mean() - L.mean().pow(2)).clamp(min=0.0)
                ttengrad = (
                    ((Gx.pow(2) + Gy.pow(2)).sqrt() > _tenengrad_thresh).float().mean()
                )
            return float(
                (_comb_weight * var_lap + (1.0 - _comb_weight) * ttengrad).item()
            )

        score_new_original = (
            _combined_from_lg(f_orig_face[0], f_orig_face[1], f_orig_face[2]) * 100.0
            + adjust_sharpness / 10.0
        )

        L_o, Gx_o, Gy_o = f_swap_orig[0], f_swap_orig[1], f_swap_orig[2]
        L_s, Gx_s, Gy_s = f_swap[0], f_swap[1], f_swap[2]

        # Binary search for scalar alpha
        alpha = 1.0
        max_iterations = 7
        alpha_min, alpha_max = 0.0, 1.0
        tolerance = 0.5
        min_alpha_change = 0.05
        iteration = 0
        prev_alpha = alpha
        iteration_blur = 0

        while iteration < max_iterations:
            if alpha == 1.0:
                score_new_swap = _combined_from_lg(L_s, Gx_s, Gy_s) * 100.0
            elif alpha == 0.0:
                score_new_swap = _combined_from_lg(L_o, Gx_o, Gy_o) * 100.0
            else:
                one_minus = 1.0 - alpha
                score_new_swap = (
                    _combined_from_lg(
                        L_s * alpha + L_o * one_minus,
                        Gx_s * alpha + Gx_o * one_minus,
                        Gy_s * alpha + Gy_o * one_minus,
                    )
                    * 100.0
                )
            sharpness_diff = score_new_swap - score_new_original

            if abs(sharpness_diff) < tolerance:
                break

            if sharpness_diff < 0:
                if alpha > 0.99:
                    prev_alpha = alpha
                    break
                alpha_min = alpha
                alpha = (alpha + alpha_max) / 2.0
            else:
                alpha_max = alpha
                alpha = (alpha + alpha_min) / 2.0

            # Very small alpha -> blur fallback on base (1-channel grayscale blur is
            # mathematically identical to blurring RGB then averaging channels)
            if sharpness_diff >= 0 and alpha < 0.07:
                prev_alpha = 0.0
                max_blur_strength = 10

                for bs in range(max_blur_strength + 1):
                    if bs == 0:
                        score_new_swap_b = _combined_from_lg(L_o, Gx_o, Gy_o) * 100.0
                    else:
                        k_size = int(2 * bs + 1)
                        s_val = float(max(bs * 0.1, 1e-6))
                        gray_blurred = faceutil.gaussian_blur_fast(
                            gray_swap_orig, kernel_size=k_size, sigma=s_val
                        )
                        fb = F.conv2d(gray_blurred, k_fused, padding=1)[0]
                        score_new_swap_b = (
                            _combined_from_lg(fb[0], fb[1], fb[2]) * 100.0
                        )
                    sharpness_diff_b = score_new_swap_b - score_new_original

                    if sharpness_diff_b < 0:
                        iteration_blur = 0 if bs == 0 else (bs - 1)
                        break
                    if abs(sharpness_diff_b) <= tolerance:
                        iteration_blur = bs
                        break
                    iteration_blur = bs
                break

            if abs(prev_alpha - alpha) < min_alpha_change:
                prev_alpha = (prev_alpha + alpha) / 2.0
                if abs(prev_alpha) <= 0.05:
                    prev_alpha = 0.0
                break

            prev_alpha = alpha
            iteration += 1

        # Per-pixel alpha map, derived from sharpness distribution
        if alpha_map_enable and (prev_alpha > 0.0):
            # Build the *final* composite (for a stable map), then sharpness map of it
            swap_for_map = swap.to(
                device=swap_original.device, dtype=swap_original.dtype
            )
            if swap_for_map.shape[-2:] != swap_original.shape[-2:]:
                swap_for_map = (
                    F.interpolate(
                        swap_for_map.unsqueeze(0).float(),
                        size=swap_original.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
                    .squeeze(0)
                    .to(dtype=swap_original.dtype)
                )
            swap_final = swap_for_map * prev_alpha + swap_original * (1 - prev_alpha)

            s_map = self.sharpness_map(
                swap_final,
                mask=swap_mask,
                tenengrad_thresh=0.05,
                comb_weight=0.5,
                smooth_kernel=(
                    (int(alpha_map_blur) | 1)
                    if (alpha_map_blur and int(alpha_map_blur) > 1)
                    else 0
                ),
            )

            # Mean sharpness inside mask (or global)
            if swap_mask is not None:
                m = (
                    (swap_mask if swap_mask.dim() == 2 else swap_mask.squeeze(0))
                    .float()
                    .to(s_map.device)
                )
                if m.shape[-2:] != s_map.shape[-2:]:
                    m = F.interpolate(
                        m.unsqueeze(0).unsqueeze(0),
                        size=s_map.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                denom = m.sum().clamp_min(1.0)
                mu = (s_map * m).sum() / denom
            else:
                mu = s_map.mean()

            # Deviation map around mean, scale around prev_alpha
            dev = (s_map - mu).clamp(-1.0, 1.0)
            alpha_map = prev_alpha * (1.0 + alpha_map_strength * dev)
            alpha_map = alpha_map.clamp(0.0, 1.0)

            # Keep outside-face area at scalar prev_alpha (if a mask is provided)
            if swap_mask is not None:
                alpha_map = alpha_map * m + prev_alpha * (1.0 - m)

            return alpha_map.unsqueeze(0), iteration_blur

        # Fallback: scalar like before
        return prev_alpha, iteration_blur

    @torch.no_grad()
    def sharpness_score(
        self,
        image: torch.Tensor,
        mask: torch.Tensor = None,
        tenengrad_thresh: float = 0.05,
        comb_weight: float = 0.5,
    ) -> dict:
        """
        Calculates three sharpness metrics on an RGB image:
          1) var_lap: Variance of Laplacian
          2) tten: Thresholded Tenengrad (Proportion of strong edges)
          3) combined: comb_weight*var_lap + (1-comb_weight)*tten

        Args:
            image: Tensor [3, H, W], float in [0..1]
            mask:  optional Tensor [H, W] or [1, H, W] with 1=valid, 0=ignore
            tenengrad_thresh: Threshold for Tenengrad (0..1)
            comb_weight: Weight for var_lap in combination (0..1)

        Returns:
            {
              "var_lap": float Tensor,
              "ttengrad": float Tensor,
              "combined": float Tensor
            }
        """
        image = image / 255.0

        # 1) Grayscale [1,1,H,W]
        gray = image.mean(dim=0, keepdim=True).unsqueeze(0)

        # 2) Optional Mask on [H,W]
        if mask is not None:
            m = mask.float()
            if m.dim() == 3:  # [1,H,W]
                m = m.squeeze(0)
        else:
            m = None

        def valid_count(t):
            return m.sum().clamp(min=1.0) if m is not None else t.numel()

        # Fused single 3-output conv for [Laplacian, Sobel-X, Sobel-Y]
        k_fused = self.kernel_lap_sobel.to(device=gray.device, dtype=gray.dtype)
        feats = F.conv2d(gray, k_fused, padding=1)[0]
        L, Gx, Gy = feats[0], feats[1], feats[2]

        # --- Variance of Laplacian ---
        L2 = L.pow(2)
        if m is not None:
            L = L * m
            L2 = L2 * m
        cnt = valid_count(L2)
        mean_L2 = L2.sum() / cnt
        mean_L = L.sum() / cnt
        var_lap = (mean_L2 - mean_L.pow(2)).clamp(min=0.0)

        # --- Thresholded Tenengrad ---
        G = (Gx.pow(2) + Gy.pow(2)).sqrt()
        if m is not None:
            G = G * m
        total = cnt
        strong = (G > tenengrad_thresh).float().sum()
        ttengrad = strong / total

        # --- Combined Score ---
        combined = comb_weight * var_lap + (1 - comb_weight) * ttengrad

        return {"var_lap": var_lap, "ttengrad": ttengrad, "combined": combined}

    @torch.no_grad()
    def sharpness_map(
        self,
        image: torch.Tensor,  # [3,H,W], float in [0..255]
        mask: torch.Tensor | None = None,
        tenengrad_thresh: float = 0.05,
        comb_weight: float = 0.5,
        smooth_kernel: int = 5,  # odd; 0/1 = no blur
    ) -> torch.Tensor:
        """
        Returns a normalized per-pixel sharpness map in [0..1] with shape [H,W].
        Combines Laplacian energy + gradient magnitude (Tenengrad-like).
        """
        eps = 1e-8
        device = image.device

        # [3,H,W] -> [1,1,H,W] gray, range [0..1]
        gray = (image / 255.0).mean(dim=0, keepdim=True).unsqueeze(0)

        # Fused single 3-output conv for [Laplacian, Sobel-X, Sobel-Y]
        k_fused = self.kernel_lap_sobel.to(device=gray.device, dtype=gray.dtype)
        feats = F.conv2d(gray, k_fused, padding=1)[0]
        lap = feats[0]  # [H,W]
        gx = feats[1]  # [H,W]
        gy = feats[2]  # [H,W]
        grad = (gx.pow(2) + gy.pow(2)).sqrt()  # [H,W]

        q_probs = torch.tensor([0.05, 0.95], device=device, dtype=gray.dtype)

        # Robust normalization via batched percentiles inside mask (if given)
        def robust_norm(x, msk):
            if msk is not None:
                sel = x[msk > 0]
                if sel.numel() < 16:  # fallback if mask tiny
                    sel = x.reshape(-1)
            else:
                sel = x.reshape(-1)
            if sel.numel() > 0:
                qs = torch.quantile(sel, q_probs)
                p5, p95 = qs[0], qs[1]
            else:
                p5 = torch.tensor(0.0, device=device, dtype=x.dtype)
                p95 = torch.tensor(1.0, device=device, dtype=x.dtype)
            y = (x - p5) / (p95 - p5 + eps)
            return y.clamp_(0, 1)

        m = None
        if mask is not None:
            m = (mask if mask.dim() == 2 else mask.squeeze(0)).float().to(device)

        lap_n = robust_norm(lap.abs(), m)
        grad_n = robust_norm(grad, m)

        smap = comb_weight * lap_n + (1.0 - comb_weight) * grad_n  # [H,W]

        # Optional smoothing to avoid noisy alpha
        # FW-ROBUST-09: ensure kernel size is odd and at least 3
        if smooth_kernel:
            if smooth_kernel % 2 == 0:
                smooth_kernel += 1
            smooth_kernel = max(3, smooth_kernel)
        if smooth_kernel and smooth_kernel >= 3:
            k = int(smooth_kernel)
            s_val = float(max(1, k // 2))
            smap3 = smap.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

            smap = (
                faceutil.gaussian_blur_fast(smap3, kernel_size=k, sigma=s_val)
                .squeeze(0)
                .squeeze(0)
            )

        return smap.clamp(0, 1)

    @torch.no_grad()
    def apply_block_shift_gpu_jitter(
        self,
        img: torch.Tensor,
        block_size: int,
        max_amount_pixels: float,
        *,
        seed: int = 1337,
        pad_mode: str = "replicate",
        align_corners: bool = True,
    ) -> torch.Tensor:
        """
        MPEG-like Block Jitter: shifts every BxB block field by a
        deterministic (bx, by)-dependent offset in pixels.

        Args:
            img: Tensor [C, H, W] (BGR/RGB agnostic). CPU or CUDA.
            block_size: Block size B (e.g. 8).
            max_amount_pixels: max |Offset| in pixels (applied to both axes).
            seed: global seed for deterministic offsets (frame-stable).
            pad_mode: Padding mode for border (replicate|reflect|zeros).
            align_corners: as in grid_sample.

        Returns:
            Tensor [C, H, W] – same Device/Dtype as input.
        """
        seed = seed + self.worker.frame_number * 17
        assert img.ndim == 3, "expected [C,H,W]"
        C, H, W = img.shape
        device = img.device
        dtype = img.dtype

        # calculate on float32 for grid_sample if necessary
        work = (
            img
            if img.dtype in (torch.float32, torch.float16, torch.bfloat16)
            else img.float()
        )

        # Pad to multiples of B (bottom/right), crop back later
        # FW-BUG-13: use block_size directly as B; old 2**block_size was exponential
        B = max(1, int(block_size))
        H_pad = (B - (H % B)) % B
        W_pad = (B - (W % B)) % B
        if H_pad or W_pad:
            pad = (0, W_pad, 0, H_pad)  # (left, right, top, bottom)
            mode = {
                "replicate": "replicate",
                "reflect": "reflect",
                "zeros": "constant",
            }[pad_mode]
            work = F.pad(work[None], pad=pad, mode=mode).squeeze(0)
        Hp, Wp = work.shape[-2:]

        # Number of blocks
        nby = Hp // B
        nbx = Wp // B

        # --- deterministic offsets per block in range [-max, +max] ---
        # Build block coordinate fields
        by_grid, bx_grid = torch.meshgrid(
            torch.arange(nby, device=device, dtype=torch.float32),
            torch.arange(nbx, device=device, dtype=torch.float32),
            indexing="ij",
        )
        # simple Hash -> [0,1)
        h = torch.sin((bx_grid * 12.9898 + by_grid * 78.233 + float(seed)) * 43758.5453)
        frac = torch.frac(h * 0.5 + 0.5)

        # derive two independent offsets from hash
        # The / 4 scales the slider range to produce subtle MPEG-like block artifacts
        # rather than extreme pixel shifts (slider values of 40-100 become 10-25 px).
        _scaled_max = float(max_amount_pixels) / 4.0
        dx_base = ((frac) * 2.0 - 1.0) * _scaled_max

        # second "source": just another linear combo
        h2 = torch.sin(
            (bx_grid * 96.233 + by_grid * 15.987 + (float(seed) + 101)) * 12345.6789
        )
        frac2 = torch.frac(h2 * 0.5 + 0.5)
        dy_base = ((frac2) * 2.0 - 1.0) * _scaled_max

        # upsample to pixel grid by tiling each block offset BxB
        dx = torch.repeat_interleave(
            torch.repeat_interleave(dx_base, B, dim=0), B, dim=1
        )  # [Hp,Wp]
        dy = torch.repeat_interleave(
            torch.repeat_interleave(dy_base, B, dim=0), B, dim=1
        )  # [Hp,Wp]

        # --- Build Flow-Field for grid_sample ---
        xs = torch.linspace(-1.0, 1.0, Wp, device=device)
        ys = torch.linspace(-1.0, 1.0, Hp, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [Hp,Wp]
        dx_norm = (2.0 * dx) / max(Wp - 1, 1)
        dy_norm = (2.0 * dy) / max(Hp - 1, 1)

        flow_x = grid_x + dx_norm
        flow_y = grid_y + dy_norm
        flow = torch.stack([flow_x, flow_y], dim=-1)  # [Hp,Wp,2]

        warped = F.grid_sample(
            work[None],
            flow[None],
            mode="bilinear",
            padding_mode="border",
            align_corners=align_corners,
        ).squeeze(0)

        # crop back to original size if padded
        if H_pad or W_pad:
            warped = warped[..., :H, :W]

        if warped.dtype != dtype:
            warped = warped.to(dtype)

        return warped

    @torch.no_grad()
    def analyze_image(self, image):
        """
        Analyses a CHW uint8 image tensor and returns a dict of quality scores in [0, 1].

        Computed metrics:
          - ``jpeg_artifacts``: High-frequency energy (higher = more ringing/blocking).
          - ``salt_pepper_noise``: Fraction of pixels with sharp local outliers.
          - ``speckle_noise``: Mean local variance (higher = more speckle).
          - ``blur``: Inverted Laplacian edge strength (higher = blurrier).
          - ``low_contrast``: Inverted pixel standard deviation (higher = flatter).
        """
        image = image.float() / 255.0
        C, H, W = image.shape
        grayscale = torch.mean(image, dim=0, keepdim=True)
        analysis = {}
        fft = torch.fft.fft2(grayscale)
        high_freq_energy = torch.mean(torch.abs(fft))
        analysis["jpeg_artifacts"] = min(high_freq_energy.item() / 50, 1.0)
        median_filtered = F.avg_pool2d(grayscale, 3, stride=1, padding=1)
        noise_map = torch.abs(grayscale - median_filtered)
        sp_noise = torch.mean((noise_map > 0.1).float())
        analysis["salt_pepper_noise"] = min(sp_noise.item() * 10, 1.0)
        local_var = F.avg_pool2d(grayscale**2, 5, stride=1, padding=2) - (
            F.avg_pool2d(grayscale, 5, stride=1, padding=2) ** 2
        )
        speckle_noise = torch.mean(local_var)
        analysis["speckle_noise"] = min(speckle_noise.item() * 50, 1.0)

        # OPTIMIZED: Use pre-allocated Laplacian kernel aligned to grayscale's device/dtype
        kernel_lap = self.kernel_lap.to(device=grayscale.device, dtype=grayscale.dtype)
        laplace_edges = F.conv2d(grayscale.unsqueeze(0), kernel_lap, padding=1)
        edge_strength = torch.mean(torch.abs(laplace_edges))
        analysis["blur"] = 1.0 - min(edge_strength.item() * 5, 1.0)
        contrast = grayscale.std()
        analysis["low_contrast"] = 1.0 - min(contrast.item() * 10, 1.0)
        return analysis
