import json
import math
import os
import threading
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch
import numpy as np
from torchvision.transforms import v2
from skimage import transform as trans

from app.helpers.miscellaneous import (
    resolve_detector_input_size,
    resolve_kps5_detector_mode,
)
from app.processors.utils import faceutil

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker


class FaceRestorers:
    osdface_model_names = (
        "OSDFacePromptEncoder",
        "OSDFaceVAEEncoder",
        "OSDFaceUNet",
        "OSDFaceVAEDecoder",
    )

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ):
        self.models_processor = models_processor
        self.function_worker = function_worker
        self.active_model_slot1: Optional[str] = None
        self.active_model_slot2: Optional[str] = None
        self._active_extra_slots: dict[int, str] = {}
        self._slot_lock = threading.Lock()
        self._warned_models: set[str] = set()
        self._ref_ldm_cache_lock = threading.Lock()
        self._ref_ldm_input_name_cache: weakref.WeakKeyDictionary = (
            weakref.WeakKeyDictionary()
        )
        self._ref_ldm_kv_spec_cache: weakref.WeakKeyDictionary = (
            weakref.WeakKeyDictionary()
        )
        self._ref_ldm_zero_kv_cache: weakref.WeakKeyDictionary = (
            weakref.WeakKeyDictionary()
        )
        self.model_map: Dict[str, str] = {
            "GFPGAN-v1.4": "GFPGANv1.4",
            "GFPGAN-1024": "GFPGAN1024",
            "CodeFormer": "CodeFormer",
            "GPEN-256": "GPENBFR256",
            "GPEN-512": "GPENBFR512",
            "GPEN-1024": "GPENBFR1024",
            "GPEN-2048": "GPENBFR2048",
            "RestoreFormer++": "RestoreFormerPlusPlus",
            "VQFR-v2": "VQFRv2",
            "OSDFace": "OSDFace",
        }
        self._osdface_alphas_cumprod: Optional[Tuple[float, ...]] = None
        self._osdface_timestep: Optional[int] = None
        self._osdface_alpha: Optional[float] = None

    def unload_models(self) -> None:
        """Unloads all restorer models from memory and resets cached schedule state."""
        for restorer_name in set(self.model_map.values()):
            if restorer_name == "OSDFace":
                for sub_name in self.osdface_model_names:
                    self.models_processor.unload_model(sub_name)
            else:
                self.models_processor.unload_model(restorer_name)

        with self._slot_lock:
            self.active_model_slot1 = None
            self.active_model_slot2 = None
            self._active_extra_slots.clear()
        self._osdface_timestep = None
        self._osdface_alpha = None
        self._osdface_alphas_cumprod = None

    def _set_active_model(self, slot_id: int, restorer_type: str | None) -> None:
        """Update ownership before releasing an unshared model, outside the lock."""
        with self._slot_lock:
            if slot_id == 1:
                previous = self.active_model_slot1
                self.active_model_slot1 = restorer_type
            elif slot_id == 2:
                previous = self.active_model_slot2
                self.active_model_slot2 = restorer_type
            else:
                previous = self._active_extra_slots.pop(slot_id, None)
                if restorer_type is not None:
                    self._active_extra_slots[slot_id] = restorer_type
            active = [self.active_model_slot1, self.active_model_slot2]
            active.extend(self._active_extra_slots.values())
            previous_model = (
                self.model_map.get(previous, previous) if previous else None
            )
            still_used = any(
                (self.model_map.get(name, name) if name else None) == previous_model
                for name in active
            )

        # Per-face and marker selections can also keep this model active.
        if (
            previous_model
            and not still_used
            and not self.models_processor.is_model_active_in_ui(previous_model)
        ):
            self.models_processor.unload_model(previous_model)

    def release_extra_slot(self, slot_id: int) -> None:
        if slot_id < 3:
            raise ValueError("Only auxiliary restorer slots can be released here")
        self._set_active_model(slot_id, None)

    def _get_model_session(self, model_name: str) -> Optional[Any]:
        """
        Gets the model session by calling the centralized, provider-aware loader
        in ModelsProcessor. This ensures correct logging, caching, and provider handling.
        """
        # All complex logic is now delegated to the main loader.
        ort_session = self.models_processor.load_model(model_name)
        if not ort_session:
            if model_name not in self._warned_models:
                print(
                    f"[WARN] Model '{model_name}' failed to load or is not available. This operation will be skipped."
                )
                self._warned_models.add(model_name)
            return None
        return ort_session

    def _run_model_with_lazy_build_check(
        self, model_name: str, ort_session: Any, io_binding: Any
    ) -> None:
        """
        Runs the ONNX session with IOBinding, handling TensorRT lazy build dialogs.
        This centralizes the try/finally logic for showing/hiding the build progress dialog
        and includes the critical synchronization step for CUDA or other devices.

        Args:
            model_name (str): The name of the model being run.
            ort_session: The ONNX Runtime session instance.
            io_binding: The pre-configured IOBinding object.
        """
        is_lazy_build: bool = self.models_processor.check_and_clear_pending_build(
            model_name
        )
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            self.function_worker.run_ort_with_iobinding(ort_session, io_binding)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    def _ensure_osdface_scheduler_loaded(self) -> Optional[Tuple[float, ...]]:
        """Loads and caches the static alphas_cumprod schedule to prevent disk I/O during playback."""
        if self._osdface_alphas_cumprod is not None:
            return self._osdface_alphas_cumprod

        scheduler_path = self.models_processor.models_path.get("OSDFaceScheduler")
        if not scheduler_path:
            if "OSDFaceScheduler" not in self._warned_models:
                print("[WARN] OSDFace scheduler metadata path is not registered.")
                self._warned_models.add("OSDFaceScheduler")
            return None

        sched_file = Path(scheduler_path)
        if not sched_file.is_file():
            if "OSDFaceScheduler" not in self._warned_models:
                print(
                    f"[WARN] OSDFace scheduler metadata file not found at: {scheduler_path}"
                )
                self._warned_models.add("OSDFaceScheduler")
            return None

        try:
            scheduler_data = json.loads(sched_file.read_text(encoding="utf-8"))
            alphas_cumprod = scheduler_data.get("alphas_cumprod")
            if not isinstance(alphas_cumprod, list) or len(alphas_cumprod) == 0:
                print(
                    "[WARN] OSDFace scheduler metadata contains an invalid 'alphas_cumprod' schedule."
                )
                return None
            self._osdface_alphas_cumprod = tuple(float(a) for a in alphas_cumprod)
            return self._osdface_alphas_cumprod
        except Exception as exc:
            print(f"[WARN] Failed to read OSDFace scheduler metadata: {exc}")
            return None

    def _get_osdface_alpha(self, timestep_value: int) -> Optional[Tuple[int, float]]:
        """Returns the bounded timestep index and alpha from the immutable schedule."""
        alphas_cumprod = self._ensure_osdface_scheduler_loaded()
        if alphas_cumprod is None:
            return None

        timestep: int = max(0, min(int(timestep_value), len(alphas_cumprod) - 1))
        alpha: float = alphas_cumprod[timestep]
        return timestep, alpha

    @torch.no_grad()
    def apply_facerestorer(
        self,
        swapped_face_upscaled: torch.Tensor,
        restorer_det_type: str,
        restorer_type: str,
        restorer_blend: float,
        fidelity_weight: float,
        detect_score: float,
        target_kps: Optional[np.ndarray] = None,
        slot_id: int = 1,
        osdface_timestep: int = 399,
        osdface_latent_strength: float = 1.0,
        redetect_reference: bool = False,
        blend_dst: Optional[np.ndarray] = None,
        cached_redetected_kps: Optional[np.ndarray] = None,
        redetect_attempted: bool = False,
    ) -> torch.Tensor:
        model_name_to_load = self.model_map.get(restorer_type)
        if not model_name_to_load:
            return swapped_face_upscaled

        # Slot 3 belongs to the detailer; never evict a model owned by another slot.
        self._set_active_model(slot_id, restorer_type)

        # If using a separate detection mode
        did_warp = False
        tform = None
        if restorer_det_type in ["Blend", "Reference"]:
            dst: Any = None
            if restorer_det_type == "Blend":
                # Set up Transformation from the active swapper's canonical 512px
                # template (or default arcface128 when not supplied) into FFHQ space.
                if (
                    blend_dst is not None
                    and isinstance(blend_dst, np.ndarray)
                    and blend_dst.shape == (5, 2)
                ):
                    dst = blend_dst.astype(np.float32, copy=False)
                else:
                    dst = self.models_processor.arcface_dst * 4.0
                    dst[:, 0] += 32.0

            elif restorer_det_type == "Reference":
                # Hybrid Reference alignment: keep fast, jitter-free target_kps on
                # normal swaps, and re-detect 5-pt landmarks when geometry edits
                # (Expression Restorer, Face Editor, Face Shaping) shifted features.
                dst = None
                if (
                    redetect_reference
                    and cached_redetected_kps is not None
                    and isinstance(cached_redetected_kps, np.ndarray)
                    and cached_redetected_kps.shape == (5, 2)
                    and bool(np.isfinite(cached_redetected_kps).all())
                ):
                    dst = cached_redetected_kps
                elif (redetect_reference and not redetect_attempted) or (
                    target_kps is None or len(target_kps) == 0
                ):
                    control = getattr(
                        getattr(self.models_processor, "main_window", None),
                        "control",
                        None,
                    )
                    has_target_kps = target_kps is not None and len(target_kps) > 0
                    detect_mode = resolve_kps5_detector_mode(
                        control,
                        bbox_only_fallback=None if has_target_kps else "RetinaFace",
                    )
                    if detect_mode is not None:
                        try:
                            score_01 = (
                                float(detect_score) / 100.0
                                if float(detect_score) > 1.0
                                else float(detect_score)
                            )
                            detector_input_size = resolve_detector_input_size(
                                control,
                                detect_mode,
                            )
                            _, kpss_5_det, _ = self.function_worker.run_detect(
                                swapped_face_upscaled,
                                detect_mode=detect_mode,
                                max_num=1,
                                score=score_01,
                                input_size=detector_input_size,
                                use_landmark_detection=False,
                                bypass_bytetrack=True,
                                pad_frac=0.25,
                            )
                            if kpss_5_det is not None and len(kpss_5_det) > 0:
                                dst = kpss_5_det[0]
                        except Exception:
                            dst = None
                if dst is None:
                    if target_kps is None or len(target_kps) == 0:
                        print(
                            "[WARN] 'Reference' alignment selected, but no target landmarks (target_kps) were provided. Skipping restoration."
                        )
                        return swapped_face_upscaled
                    dst = target_kps

            try:
                # Use from_estimate constructor instead of .estimate()
                if hasattr(trans.SimilarityTransform, "from_estimate"):
                    tform = trans.SimilarityTransform.from_estimate(
                        dst, self.models_processor.FFHQ_kps
                    )
                else:
                    tform = trans.SimilarityTransform()
                    tform.estimate(dst, self.models_processor.FFHQ_kps)
            except Exception:
                return swapped_face_upscaled

            # Skip redundant forward/inverse bilinear warps when the crop
            # is already in 512x512 FFHQ alignment (e.g. CSCS + Blend mode).
            _is_identity_512 = (
                swapped_face_upscaled.shape[-2],
                swapped_face_upscaled.shape[-1],
            ) == (512, 512) and np.allclose(
                tform.params[0:2],
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
                atol=1e-4,
            )
            if not _is_identity_512:
                m_fwd_np = np.asarray(tform.params[0:2], dtype=np.float64)
                img_b = (
                    swapped_face_upscaled.unsqueeze(0)
                    if swapped_face_upscaled.dim() == 3
                    else swapped_face_upscaled
                )

                # warp_affine_fast allocates a new tensor here, so we own this memory space.
                temp = faceutil.warp_affine_fast(
                    img_b.to(dtype=torch.float32, non_blocking=True),
                    m_fwd_np,
                    dsize=(512, 512),
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                ).squeeze(0)

                # Safe to perform in-place math since 'temp' is a brand new tensor
                temp.mul_(1.0 / 255.0)
                did_warp = True

        if not did_warp:
            # If we did not warp the image, we MUST clone the original tensor
            # copy=True safely detaches it for this thread; in-place math saves a VRAM allocation.
            temp = swapped_face_upscaled.to(
                dtype=torch.float32, copy=True, non_blocking=True
            ).mul_(1.0 / 255.0)

        # High-Fidelity Scaling BEFORE Normalization
        # Use Bicubic to preserve eyelashes/pores, and clamp to prevent GAN ringing artifacts.
        if restorer_type == "GPEN-1024":
            temp = v2.functional.resize(
                temp,
                [1024, 1024],
                interpolation=v2.InterpolationMode.BICUBIC,
                antialias=False,
            )
            temp.clamp_(0.0, 1.0)  # Kill bicubic overshoot
        elif restorer_type == "GPEN-2048":
            temp = v2.functional.resize(
                temp,
                [2048, 2048],
                interpolation=v2.InterpolationMode.BICUBIC,
                antialias=False,
            )
            temp.clamp_(0.0, 1.0)
        elif restorer_type == "GPEN-256":
            temp = v2.functional.resize(
                temp,
                [256, 256],
                interpolation=v2.InterpolationMode.BICUBIC,
                antialias=True,
            )
            temp.clamp_(0.0, 1.0)
        elif (temp.shape[-2], temp.shape[-1]) != (512, 512):
            # All 512-input restorers (GFPGAN-v1.4, GFPGAN-1024, CodeFormer,
            # GPEN-512, RestoreFormer++, VQFR-v2, OSDFace) expect 512x512 input
            temp = v2.functional.resize(
                temp,
                [512, 512],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
            temp.clamp_(0.0, 1.0)

        # In-place normalization [-1, 1]
        temp = v2.functional.normalize(
            temp, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True
        )
        temp = torch.unsqueeze(temp, 0).contiguous()

        # Bindings
        outpred: Optional[torch.Tensor] = None

        if restorer_type == "GFPGAN-v1.4":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_GFPGAN(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GFPGAN-1024":
            outpred = torch.empty(
                (1, 3, 1024, 1024),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_GFPGAN1024(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "CodeFormer":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_codeformer(temp, outpred, fidelity_weight) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-256":
            outpred = torch.empty(
                (1, 3, 256, 256),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_GPEN_256(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-512":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_GPEN_512(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-1024":
            outpred = torch.empty(
                (1, 3, 1024, 1024),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_GPEN_1024(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "GPEN-2048":
            outpred = torch.empty(
                (1, 3, 2048, 2048),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_GPEN_2048(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "RestoreFormer++":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_RestoreFormerPlusPlus(temp, outpred) is False:
                return swapped_face_upscaled

        elif restorer_type == "VQFR-v2":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            if self.run_VQFR_v2(temp, outpred, fidelity_weight) is False:
                return swapped_face_upscaled

        elif restorer_type == "OSDFace":
            outpred = torch.empty(
                (1, 3, 512, 512),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()
            success: bool = self.run_OSDFace(
                temp,
                outpred,
                timestep_value=osdface_timestep,
                latent_strength=osdface_latent_strength,
            )
            if not success:
                # Immediate non-corrupting fallback if inference fails
                return swapped_face_upscaled

        if outpred is None:
            return swapped_face_upscaled

        # Fused in-place math: ((x clamped [-1, 1]) + 1.0) * 127.5 -> [0.0, 255.0]
        outpred = outpred.squeeze(0).clamp_(-1.0, 1.0).add_(1.0).mul_(127.5)

        # High-Fidelity Downscaling
        if restorer_type in ["GPEN-256", "GPEN-1024", "GPEN-2048", "GFPGAN-1024"]:
            outpred = v2.functional.resize(
                outpred,
                [512, 512],
                interpolation=v2.InterpolationMode.BICUBIC,
                antialias=True,
            )
            outpred.clamp_(0.0, 255.0)  # Suppress ringing artifacts after downscale

        # Invert Transform
        if did_warp and tform is not None:
            m_inv_np = np.asarray(tform.inverse.params[0:2], dtype=np.float64)
            out_b = outpred.unsqueeze(0) if outpred.dim() == 3 else outpred
            dsize: Tuple[int, int] = (
                swapped_face_upscaled.shape[1],
                swapped_face_upscaled.shape[2],
            )

            outpred = faceutil.warp_affine_fast(
                out_b,
                m_inv_np,
                dsize=(dsize[0], dsize[1]),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0)

            valid_mask = faceutil.build_feathered_warp_valid_mask(
                int(out_b.shape[-2]),
                int(out_b.shape[-1]),
                m_inv_np,
                (dsize[0], dsize[1]),
                inset=2,
                feather=8,
                device=outpred.device,
            )
            orig_f = swapped_face_upscaled.to(
                device=outpred.device, dtype=outpred.dtype, non_blocking=True
            )
            outpred = torch.lerp(orig_f, outpred, valid_mask)
            del valid_mask, orig_f

        elif (outpred.shape[-2], outpred.shape[-1]) != (
            swapped_face_upscaled.shape[-2],
            swapped_face_upscaled.shape[-1],
        ):
            # Scale back to original frame crop bounds if not using affine warping
            outpred = v2.functional.resize(
                outpred,
                [swapped_face_upscaled.shape[-2], swapped_face_upscaled.shape[-1]],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
            outpred.clamp_(0.0, 255.0)

        return outpred

    @torch.no_grad()
    def run_OSDFace(
        self,
        image: torch.Tensor,
        output: torch.Tensor,
        timestep_value: int = 399,
        latent_strength: float = 1.0,
    ) -> bool:
        """
        Executes the One-Step Diffusion Face restoration pipeline.
        Returns True if inference succeeded, or False on missing models / invalid metadata.
        """
        scheduler_state = self._get_osdface_alpha(int(timestep_value))
        if scheduler_state is None:
            return False
        timestep_idx, alpha_value = scheduler_state
        latent_strength_clamped: float = max(0.0, min(float(latent_strength), 1.0))

        bind_device = self.models_processor.device
        bind_device_type = self.models_processor.device_type
        bind_device_id = self.models_processor.binding_device_id

        # Ensure input lives on bind_device as contiguous float32 before binding data_ptr() (M-17).
        if (
            image.device != torch.device(bind_device)
            or image.dtype != torch.float32
            or not image.is_contiguous()
        ):
            image = image.to(
                device=bind_device, dtype=torch.float32, non_blocking=True
            ).contiguous()

        # MEM-01: Track newly loaded stages so a failure in a later stage rolls
        # back earlier sub-models instead of stranding them in VRAM.
        newly_loaded: list[str] = []

        def _acquire_osd_stage(stage_name: str):
            already_loaded = self.models_processor.models.get(stage_name) is not None
            session = self._get_model_session(stage_name)
            if session is not None and not already_loaded:
                newly_loaded.append(stage_name)
            return session

        def _rollback_osd_stages() -> None:
            if not newly_loaded:
                return
            scope_fn = getattr(self.models_processor, "_force_unload_scope", None)
            if callable(scope_fn):
                with scope_fn():
                    for stage_name in reversed(newly_loaded):
                        self.models_processor.unload_model(
                            stage_name, force_immediate=True
                        )
            else:
                for stage_name in reversed(newly_loaded):
                    self.models_processor.unload_model(stage_name, force_immediate=True)

        try:
            # 1. Prompt Encoder (Maps image [-1, 1] to [0, 1])
            prompt_input = image.mul(0.5).add(0.5).clamp_(0.0, 1.0).contiguous()
            prompt_embeds = torch.empty(
                (1, 77, 1024), dtype=torch.float32, device=bind_device
            ).contiguous()

            prompt_session = _acquire_osd_stage("OSDFacePromptEncoder")
            if prompt_session is None:
                _rollback_osd_stages()
                return False
            io_binding_prompt = prompt_session.io_binding()
            io_binding_prompt.bind_input(
                name="lq_0_1",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(prompt_input.shape),
                buffer_ptr=prompt_input.data_ptr(),
            )
            io_binding_prompt.bind_output(
                name="prompt_embeds",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(prompt_embeds.shape),
                buffer_ptr=prompt_embeds.data_ptr(),
            )
            self._run_model_with_lazy_build_check(
                "OSDFacePromptEncoder", prompt_session, io_binding_prompt
            )
            del io_binding_prompt, prompt_input

            # 2. VAE Encoder (Maps image [-1, 1] to latent space)
            latent = torch.empty(
                (1, 4, 64, 64), dtype=torch.float32, device=bind_device
            ).contiguous()
            vae_encoder_session = _acquire_osd_stage("OSDFaceVAEEncoder")
            if vae_encoder_session is None:
                _rollback_osd_stages()
                return False
            io_binding_enc = vae_encoder_session.io_binding()
            io_binding_enc.bind_input(
                name="lq_neg1_1",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(image.shape),
                buffer_ptr=image.data_ptr(),
            )
            io_binding_enc.bind_output(
                name="latent",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(latent.shape),
                buffer_ptr=latent.data_ptr(),
            )
            self._run_model_with_lazy_build_check(
                "OSDFaceVAEEncoder", vae_encoder_session, io_binding_enc
            )
            del io_binding_enc

            # 3. UNet (Predicts epsilon noise conditioned on prompt and timestep)
            noise_pred = torch.empty_like(latent).contiguous()
            timestep_tensor = torch.tensor(
                [timestep_idx], dtype=torch.int64, device=bind_device
            ).contiguous()
            unet_session = _acquire_osd_stage("OSDFaceUNet")
            if unet_session is None:
                _rollback_osd_stages()
                return False
            io_binding_unet = unet_session.io_binding()
            io_binding_unet.bind_input(
                name="latent",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(latent.shape),
                buffer_ptr=latent.data_ptr(),
            )
            io_binding_unet.bind_input(
                name="timestep",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.int64,
                shape=tuple(timestep_tensor.shape),
                buffer_ptr=timestep_tensor.data_ptr(),
            )
            io_binding_unet.bind_input(
                name="prompt_embeds",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(prompt_embeds.shape),
                buffer_ptr=prompt_embeds.data_ptr(),
            )
            io_binding_unet.bind_output(
                name="noise_pred",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(noise_pred.shape),
                buffer_ptr=noise_pred.data_ptr(),
            )
            self._run_model_with_lazy_build_check(
                "OSDFaceUNet", unet_session, io_binding_unet
            )
            del io_binding_unet, prompt_embeds, timestep_tensor

            # 4. Fused Tweedie Reconstruction: x0 = (latent - sqrt(1 - alpha) * noise_pred) / sqrt(alpha)
            sqrt_beta: float = math.sqrt(max(0.0, 1.0 - alpha_value))
            sqrt_alpha: float = math.sqrt(max(1e-8, alpha_value))
            x0_latent = torch.add(latent, noise_pred, alpha=-sqrt_beta).div_(sqrt_alpha)
            del noise_pred

            if latent_strength_clamped < 1.0:
                x0_latent = torch.lerp(
                    latent, x0_latent, latent_strength_clamped
                ).contiguous()
            del latent

            # 5. VAE Decoder (Decodes x0_latent back to image [0, 1])
            decoded = torch.empty(
                (1, 3, 512, 512), dtype=torch.float32, device=bind_device
            ).contiguous()
            vae_decoder_session = _acquire_osd_stage("OSDFaceVAEDecoder")
            if vae_decoder_session is None:
                _rollback_osd_stages()
                return False
            io_binding_dec = vae_decoder_session.io_binding()
            io_binding_dec.bind_input(
                name="x0_latent",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(x0_latent.shape),
                buffer_ptr=x0_latent.data_ptr(),
            )
            io_binding_dec.bind_output(
                name="image_0_1",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(decoded.shape),
                buffer_ptr=decoded.data_ptr(),
            )
            self._run_model_with_lazy_build_check(
                "OSDFaceVAEDecoder", vae_decoder_session, io_binding_dec
            )
            del io_binding_dec, x0_latent
        except Exception:
            _rollback_osd_stages()
            raise

        # 6. In-place conversion from [0, 1] into [-1, 1] directly on pre-allocated output buffer
        output.copy_(decoded).mul_(2.0).sub_(1.0)
        del decoded
        return True

    @torch.no_grad()
    def run_vae_encoder(
        self, image_input_tensor: torch.Tensor, output_latent_tensor: torch.Tensor
    ) -> bool:
        """
        Runs the VAE encoder model.
        image_input_tensor: Batch x 3 x Height x Width, float32, normalized to [-1, 1]
        output_latent_tensor: Placeholder for Batch x 8 x LatentH x LatentW, float32
        """
        model_name = "RefLDMVAEEncoder"
        # FR-BUG-04: use .get() to avoid KeyError when model is not yet loaded
        ort_session = self.models_processor.models.get(model_name)
        if ort_session is None:
            # Lazy reload via unified facade in case clear_gpu_memory() cleared the session
            self.function_worker.ensure_denoiser_models_loaded()
            ort_session = self.models_processor.models.get(model_name)
        if ort_session is None:
            error_msg = f"[ERROR] VAE Encoder model '{model_name}' not loaded when run_vae_encoder was called."
            print(error_msg)
            return False

        input_name = (
            ort_session.get_inputs()[0].name
            if ort_session.get_inputs()
            else "image_input"
        )
        output_name = (
            ort_session.get_outputs()[0].name
            if ort_session.get_outputs()
            else "latent_pre_quant_unscaled"
        )

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name=input_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=tuple(image_input_tensor.shape),
            buffer_ptr=image_input_tensor.data_ptr(),
        )
        io_binding.bind_output(
            name=output_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=tuple(output_latent_tensor.shape),
            buffer_ptr=output_latent_tensor.data_ptr(),
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    @torch.no_grad()
    def run_vae_decoder(
        self, latent_input_tensor: torch.Tensor, output_image_tensor: torch.Tensor
    ) -> bool:
        """
        Runs the VAE decoder model.
        latent_input_tensor: Batch x 8 x LatentH x LatentW, float32
        output_image_tensor: Placeholder for Batch x 3 x H x W, float32, normalized to [-1, 1]
        """
        model_name = "RefLDMVAEDecoder"
        # FR-BUG-04: use .get() to avoid KeyError when model is not yet loaded
        ort_session = self.models_processor.models.get(model_name)
        if ort_session is None:
            # Lazy reload via unified facade in case clear_gpu_memory() cleared the session
            self.function_worker.ensure_denoiser_models_loaded()
            ort_session = self.models_processor.models.get(model_name)
        if ort_session is None:
            error_msg = f"[ERROR] VAE Decoder model '{model_name}' not loaded when run_vae_decoder was called."
            print(error_msg)
            return False

        input_name = (
            ort_session.get_inputs()[0].name
            if ort_session.get_inputs()
            else "scaled_latent_input"
        )
        output_name = (
            ort_session.get_outputs()[0].name
            if ort_session.get_outputs()
            else "image_output"
        )

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name=input_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=tuple(latent_input_tensor.shape),
            buffer_ptr=latent_input_tensor.data_ptr(),
        )
        io_binding.bind_output(
            name=output_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=tuple(output_image_tensor.shape),
            buffer_ptr=output_image_tensor.data_ptr(),
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def clear_ref_ldm_zero_kv_cache(self) -> None:
        """Invalidate cached unconditional/zero K/V tensors (e.g. after writing EMA uncond cache)."""
        cache_lock = getattr(self, "_ref_ldm_cache_lock", None)
        zero_cache = getattr(self, "_ref_ldm_zero_kv_cache", None)
        if cache_lock is not None and zero_cache is not None:
            with cache_lock:
                zero_cache.clear()

    def _get_ref_ldm_session_inputs(
        self, ort_session: Any
    ) -> Tuple[frozenset[str], Dict[str, Tuple[int, ...]]]:
        """Inspects ``ort_session.get_inputs()`` once and caches both input names and K/V specs."""
        cache_lock = getattr(self, "_ref_ldm_cache_lock", None)
        name_cache = getattr(self, "_ref_ldm_input_name_cache", None)
        spec_cache = getattr(self, "_ref_ldm_kv_spec_cache", None)
        if cache_lock is not None and name_cache is not None and spec_cache is not None:
            try:
                with cache_lock:
                    cached_names = name_cache.get(ort_session)
                    cached_specs = spec_cache.get(ort_session)
                if cached_names is not None and cached_specs is not None:
                    return cached_names, cached_specs
            except TypeError:
                pass

        onnx_model_inputs = ort_session.get_inputs()
        names = frozenset(inp.name for inp in onnx_model_inputs)
        specs: Dict[str, Tuple[int, ...]] = {}
        for inp in onnx_model_inputs:
            if not (inp.name.endswith("_k_ext") or inp.name.endswith("_v_ext")):
                continue
            resolved: list[int] = []
            for idx, dim in enumerate(inp.shape):
                if isinstance(dim, int) and dim > 0:
                    resolved.append(dim)
                elif idx == 3:
                    resolved.append(self._ref_ldm_single_source_tokens(inp.name))
                else:
                    resolved.append(1)
            specs[inp.name] = tuple(resolved)

        if cache_lock is not None:
            try:
                with cache_lock:
                    if name_cache is not None:
                        name_cache[ort_session] = names
                    if spec_cache is not None:
                        spec_cache[ort_session] = specs
            except TypeError:
                pass
        return names, specs

    def _get_ref_ldm_input_names(self, ort_session: Any) -> frozenset[str]:
        """Caches all input names of a RefLDM UNet session for v0.0.1 / v0.0.3 compatibility."""
        names, _ = self._get_ref_ldm_session_inputs(ort_session)
        return names

    @staticmethod
    def _ref_ldm_single_source_tokens(onnx_kv_name: str) -> int:
        """Return 1-source spatial token count for a RefLDM external K/V layer (64x64 latent)."""
        if any(
            p in onnx_kv_name
            for p in (
                "input_blocks_4_1",
                "input_blocks_5_1",
                "output_blocks_6_1",
                "output_blocks_7_1",
                "output_blocks_8_1",
            )
        ):
            return 1024
        if any(
            p in onnx_kv_name
            for p in (
                "input_blocks_7_1",
                "input_blocks_8_1",
                "output_blocks_3_1",
                "output_blocks_4_1",
                "output_blocks_5_1",
            )
        ):
            return 256
        if any(
            p in onnx_kv_name
            for p in (
                "input_blocks_10_1",
                "input_blocks_11_1",
                "middle_block_1",
                "output_blocks_0_1",
                "output_blocks_1_1",
                "output_blocks_2_1",
            )
        ):
            return 64
        return 1

    def _get_ref_ldm_kv_specs(self, ort_session: Any) -> Dict[str, Tuple[int, ...]]:
        """Caches RefLDM UNet external K/V input name -> 1-source default shape mapping per ORT session."""
        _, specs = self._get_ref_ldm_session_inputs(ort_session)
        return specs

    def prepare_ref_ldm_kv_tensors(
        self,
        ort_session: Any,
        kv_tensor_map: Optional[Dict[str, Dict[str, torch.Tensor]]],
        bind_device: Any,
    ) -> Dict[str, torch.Tensor]:
        """Formats external K/V tensors once for reuse across all DDIM/DPM steps.

        Uses zero-copy ``unsqueeze(0)`` views whenever the source tensor already
        resides on ``bind_device`` as contiguous float32.
        """
        if not kv_tensor_map or ort_session is None:
            return {}
        onnx_kv_input_names_to_shape = self._get_ref_ldm_kv_specs(ort_session)
        target_dev = torch.device(bind_device)
        prepared: Dict[str, torch.Tensor] = {}
        for pt_module_name, kv_pair in kv_tensor_map.items():
            onnx_base_name = pt_module_name.replace(".", "_")
            k_name_onnx = f"{onnx_base_name}_k_ext"
            v_name_onnx = f"{onnx_base_name}_v_ext"

            k_tensor_original = kv_pair.get("k")
            v_tensor_original = kv_pair.get("v")

            if (
                k_tensor_original is not None
                and k_name_onnx in onnx_kv_input_names_to_shape
            ):
                if (
                    k_tensor_original.device == target_dev
                    and k_tensor_original.dtype == torch.float32
                    and k_tensor_original.is_contiguous()
                ):
                    prepared[k_name_onnx] = k_tensor_original.unsqueeze(0)
                else:
                    prepared[k_name_onnx] = (
                        k_tensor_original.unsqueeze(0)
                        .to(device=target_dev, dtype=torch.float32, non_blocking=True)
                        .contiguous()
                    )

            if (
                v_tensor_original is not None
                and v_name_onnx in onnx_kv_input_names_to_shape
            ):
                if (
                    v_tensor_original.device == target_dev
                    and v_tensor_original.dtype == torch.float32
                    and v_tensor_original.is_contiguous()
                ):
                    prepared[v_name_onnx] = v_tensor_original.unsqueeze(0)
                else:
                    prepared[v_name_onnx] = (
                        v_tensor_original.unsqueeze(0)
                        .to(device=target_dev, dtype=torch.float32, non_blocking=True)
                        .contiguous()
                    )
        return prepared

    def build_ref_ldm_unet_iobinding(
        self,
        ort_session: Any,
        *,
        x_noisy_plus_lq_latent: torch.Tensor,
        timesteps_tensor: torch.Tensor,
        is_ref_flag_tensor: torch.Tensor,
        use_reference_exclusive_path_globally_tensor: torch.Tensor,
        prepared_kv_tensors: Dict[str, torch.Tensor],
        output_unet_tensor: torch.Tensor,
    ) -> Tuple[Any, List[torch.Tensor]]:
        """Pre-binds all 37 RefLDM UNet GPU buffers once for reuse across a full sampling loop.

        Callers must keep the returned ``keep_alive_tensors`` alive for as long as the
        binding is reused and mutate ``x_noisy_plus_lq_latent`` / ``timesteps_tensor``
        strictly in-place so buffer addresses never change.
        """
        onnx_output_name = "unet_output"
        io_binding = ort_session.io_binding()
        bind_device_type = self.models_processor.device_type
        bind_device = self.models_processor.device
        bind_device_id = self.models_processor.binding_device_id

        session_input_names = self._get_ref_ldm_input_names(ort_session)

        io_binding.bind_input(
            name="x_noisy_plus_lq_latent",
            device_type=bind_device_type,
            device_id=bind_device_id,
            element_type=np.float32,
            shape=tuple(x_noisy_plus_lq_latent.shape),
            buffer_ptr=x_noisy_plus_lq_latent.data_ptr(),
        )
        io_binding.bind_input(
            name="timesteps",
            device_type=bind_device_type,
            device_id=bind_device_id,
            element_type=np.int64,
            shape=tuple(timesteps_tensor.shape),
            buffer_ptr=timesteps_tensor.data_ptr(),
        )
        if "is_ref_flag_input" in session_input_names:
            io_binding.bind_input(
                name="is_ref_flag_input",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.bool_,
                shape=tuple(is_ref_flag_tensor.shape),
                buffer_ptr=is_ref_flag_tensor.data_ptr(),
            )
        if "use_reference_exclusive_path_globally_input" in session_input_names:
            io_binding.bind_input(
                name="use_reference_exclusive_path_globally_input",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.bool_,
                shape=tuple(use_reference_exclusive_path_globally_tensor.shape),
                buffer_ptr=use_reference_exclusive_path_globally_tensor.data_ptr(),
            )

        onnx_kv_input_names_to_shape = self._get_ref_ldm_kv_specs(ort_session)
        zero_kv_tensors: Optional[Dict[str, torch.Tensor]] = None
        if any(
            onnx_kv_name not in prepared_kv_tensors
            for onnx_kv_name in onnx_kv_input_names_to_shape
        ):
            zero_kv_tensors = self._get_ref_ldm_zero_kv_tensors(
                ort_session, onnx_kv_input_names_to_shape, bind_device
            )

        keep_alive_tensors: List[torch.Tensor] = [
            x_noisy_plus_lq_latent,
            timesteps_tensor,
            is_ref_flag_tensor,
            use_reference_exclusive_path_globally_tensor,
            output_unet_tensor,
        ]
        keep_alive_tensors.extend(prepared_kv_tensors.values())
        if zero_kv_tensors:
            keep_alive_tensors.extend(zero_kv_tensors.values())

        mark_immutable = getattr(io_binding, "mark_immutable", None)
        for onnx_kv_name in onnx_kv_input_names_to_shape:
            tensor_to_bind = prepared_kv_tensors.get(onnx_kv_name)
            if tensor_to_bind is None:
                tensor_to_bind = zero_kv_tensors[onnx_kv_name]  # type: ignore[index]
            io_binding.bind_input(
                name=onnx_kv_name,
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(tensor_to_bind.shape),
                buffer_ptr=tensor_to_bind.data_ptr(),
            )
            if callable(mark_immutable):
                mark_immutable(onnx_kv_name, tensor_to_bind)

        io_binding.bind_output(
            name=onnx_output_name,
            device_type=bind_device_type,
            device_id=bind_device_id,
            element_type=np.float32,
            shape=tuple(output_unet_tensor.shape),
            buffer_ptr=output_unet_tensor.data_ptr(),
        )
        return io_binding, keep_alive_tensors

    def _get_ref_ldm_zero_kv_tensors(
        self,
        ort_session: Any,
        onnx_kv_input_names_to_shape: Dict[str, Tuple[int, ...]],
        bind_device: Any,
    ) -> Dict[str, torch.Tensor]:
        """Caches read-only zero K/V tensors per (ort_session, device) for unconditional CFG runs."""
        from app.processors.utils import faceutil

        dev_key = str(bind_device)
        cache_lock = getattr(self, "_ref_ldm_cache_lock", None)
        zero_cache = getattr(self, "_ref_ldm_zero_kv_cache", None)
        cached_entries = None
        if cache_lock is not None and zero_cache is not None:
            try:
                with cache_lock:
                    per_dev = zero_cache.get(ort_session)
                    if per_dev is not None:
                        cached_entries = per_dev.get(dev_key)
            except TypeError:
                pass

        if cached_entries is not None:
            return {
                name: faceutil._cache_wait_and_record(entry)
                for name, entry in cached_entries.items()
            }

        built_tensors: Dict[str, torch.Tensor] = {}
        built_entries: Dict[str, Any] = {}
        disk_uncond_kv: Dict[str, torch.Tensor] = {}
        try:
            uncond_cache_path = os.path.join(
                "model_assets", "ref-ldm_embedding", "uncond_kv_v3_ema.pt"
            )
            if os.path.isfile(uncond_cache_path):
                payload = torch.load(
                    uncond_cache_path, map_location="cpu", weights_only=True
                )
                kv_map = payload.get("kv_map", payload) if isinstance(payload, dict) else {}
                for pt_name, pair in kv_map.items():
                    if not isinstance(pair, dict):
                        continue
                    base = pt_name.replace(".", "_")
                    for suf, key in (("k_ext", "k"), ("v_ext", "v")):
                        ten = pair.get(key)
                        if isinstance(ten, torch.Tensor):
                            disk_uncond_kv[f"{base}_{suf}"] = (
                                ten.unsqueeze(0) if ten.ndim == 3 else ten
                            )
        except Exception:
            disk_uncond_kv = {}

        for onnx_kv_name, expected_shape in onnx_kv_input_names_to_shape.items():
            cached_t = disk_uncond_kv.get(onnx_kv_name)
            if cached_t is not None and tuple(cached_t.shape) == expected_shape:
                t = cached_t.to(
                    device=bind_device, dtype=torch.float32, non_blocking=True
                ).contiguous()
            else:
                t = torch.zeros(
                    expected_shape, dtype=torch.float32, device=bind_device
                ).contiguous()
            built_tensors[onnx_kv_name] = t
            built_entries[onnx_kv_name] = faceutil._cache_record_ready(t)

        if cache_lock is not None and zero_cache is not None:
            try:
                with cache_lock:
                    per_dev = zero_cache.setdefault(ort_session, {})
                    per_dev[dev_key] = built_entries
            except TypeError:
                pass
        return built_tensors

    @torch.no_grad()
    def run_ref_ldm_unet(
        self,
        x_noisy_plus_lq_latent: torch.Tensor,
        timesteps_tensor: torch.Tensor,
        is_ref_flag_tensor: torch.Tensor,
        use_reference_exclusive_path_globally_tensor: torch.Tensor,
        kv_tensor_map: Optional[Dict[str, Dict[str, torch.Tensor]]],
        output_unet_tensor: torch.Tensor,
        *,
        prepared_kv_tensors: Optional[Dict[str, torch.Tensor]] = None,
        io_binding: Any = None,
        prebound_io_binding: Any = None,
        prebound_session: Any = None,
    ) -> bool:
        """Runs the UNet denoiser model with external K/V inputs."""
        model_name = self.models_processor.main_window.fixed_unet_model_name
        ort_session = self.models_processor.models.get(model_name)

        if not ort_session:
            print(
                f"[ERROR] UNet model '{model_name}' not loaded when run_ref_ldm_unet was called."
            )
            return False

        if prebound_io_binding is not None and ort_session is prebound_session:
            self._run_model_with_lazy_build_check(
                model_name, ort_session, prebound_io_binding
            )
            return True

        onnx_output_name = "unet_output"
        if io_binding is None:
            io_binding = ort_session.io_binding()
        else:
            if hasattr(io_binding, "clear_binding_inputs"):
                io_binding.clear_binding_inputs()
            if hasattr(io_binding, "clear_binding_outputs"):
                io_binding.clear_binding_outputs()

        bind_device_type = self.models_processor.device_type
        bind_device = self.models_processor.device
        bind_device_id = self.models_processor.binding_device_id

        session_input_names = self._get_ref_ldm_input_names(ort_session)

        # Bind standard inputs
        io_binding.bind_input(
            name="x_noisy_plus_lq_latent",
            device_type=bind_device_type,
            device_id=bind_device_id,
            element_type=np.float32,
            shape=tuple(x_noisy_plus_lq_latent.shape),
            buffer_ptr=x_noisy_plus_lq_latent.data_ptr(),
        )
        io_binding.bind_input(
            name="timesteps",
            device_type=bind_device_type,
            device_id=bind_device_id,
            element_type=np.int64,
            shape=tuple(timesteps_tensor.shape),
            buffer_ptr=timesteps_tensor.data_ptr(),
        )
        if "is_ref_flag_input" in session_input_names:
            io_binding.bind_input(
                name="is_ref_flag_input",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.bool_,
                shape=tuple(is_ref_flag_tensor.shape),
                buffer_ptr=is_ref_flag_tensor.data_ptr(),
            )
        if "use_reference_exclusive_path_globally_input" in session_input_names:
            io_binding.bind_input(
                name="use_reference_exclusive_path_globally_input",
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.bool_,
                shape=tuple(use_reference_exclusive_path_globally_tensor.shape),
                buffer_ptr=use_reference_exclusive_path_globally_tensor.data_ptr(),
            )

        onnx_kv_input_names_to_shape = self._get_ref_ldm_kv_specs(ort_session)

        if prepared_kv_tensors is not None:
            actual_kv_tensors_for_binding = prepared_kv_tensors
        else:
            actual_kv_tensors_for_binding = self.prepare_ref_ldm_kv_tensors(
                ort_session, kv_tensor_map, bind_device
            )

        # Fetch cached zero K/V tensors only when at least one required external K/V input is missing
        zero_kv_tensors: Optional[Dict[str, torch.Tensor]] = None
        if any(
            onnx_kv_name not in actual_kv_tensors_for_binding
            for onnx_kv_name in onnx_kv_input_names_to_shape
        ):
            zero_kv_tensors = self._get_ref_ldm_zero_kv_tensors(
                ort_session, onnx_kv_input_names_to_shape, bind_device
            )

        # Keep strong references alive for the duration of the ORT call
        keep_alive_tensors: List[torch.Tensor] = list(
            actual_kv_tensors_for_binding.values()
        )
        if zero_kv_tensors:
            keep_alive_tensors.extend(zero_kv_tensors.values())

        mark_immutable = getattr(io_binding, "mark_immutable", None)
        for onnx_kv_name in onnx_kv_input_names_to_shape:
            tensor_to_bind = actual_kv_tensors_for_binding.get(onnx_kv_name)
            if tensor_to_bind is None:
                tensor_to_bind = zero_kv_tensors[onnx_kv_name]  # type: ignore[index]

            io_binding.bind_input(
                name=onnx_kv_name,
                device_type=bind_device_type,
                device_id=bind_device_id,
                element_type=np.float32,
                shape=tuple(tensor_to_bind.shape),
                buffer_ptr=tensor_to_bind.data_ptr(),
            )
            if callable(mark_immutable):
                mark_immutable(onnx_kv_name, tensor_to_bind)

        io_binding.bind_output(
            name=onnx_output_name,
            device_type=bind_device_type,
            device_id=bind_device_id,
            element_type=np.float32,
            shape=tuple(output_unet_tensor.shape),
            buffer_ptr=output_unet_tensor.data_ptr(),
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_GFPGAN(self, image: torch.Tensor, output: torch.Tensor) -> bool:
        model_name = "GFPGANv1.4"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False  # Keep the caller from reading an unwritten output buffer

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_GFPGAN1024(self, image: torch.Tensor, output: torch.Tensor) -> bool:
        model_name = "GFPGAN1024"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False  # Keep the caller from reading an unwritten output buffer

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 1024, 1024),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_GPEN_256(self, image: torch.Tensor, output: torch.Tensor) -> bool:
        model_name = "GPENBFR256"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False  # Keep the caller from reading an unwritten output buffer

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_GPEN_512(self, image: torch.Tensor, output: torch.Tensor) -> bool:
        model_name = "GPENBFR512"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False  # Keep the caller from reading an unwritten output buffer

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_GPEN_1024(self, image: torch.Tensor, output: torch.Tensor) -> bool:
        model_name = "GPENBFR1024"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False  # Keep the caller from reading an unwritten output buffer

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 1024, 1024),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 1024, 1024),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_GPEN_2048(self, image: torch.Tensor, output: torch.Tensor) -> bool:
        model_name = "GPENBFR2048"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False  # Keep the caller from reading an unwritten output buffer

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 2048, 2048),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 2048, 2048),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_codeformer(
        self,
        image: torch.Tensor,
        output: torch.Tensor,
        fidelity_weight_value: float = 0.9,
    ) -> bool:
        model_name = "CodeFormer"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="x",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=image.data_ptr(),
        )
        # Double in the original file, float in the copy made for TensorRT RTX
        w_type = next(i.type for i in ort_session.get_inputs() if i.name == "w")
        w = np.array(
            [fidelity_weight_value],
            dtype=np.float32 if w_type == "tensor(float)" else np.double,
        )
        io_binding.bind_cpu_input("w", w)
        io_binding.bind_output(
            name="y",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_VQFR_v2(
        self, image: torch.Tensor, output: torch.Tensor, fidelity_ratio_value: float
    ) -> bool:
        model_name = "VQFRv2"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False  # Keep the caller from reading an unwritten output buffer

        if not (0.0 <= fidelity_ratio_value <= 1.0):
            raise ValueError(
                f"fidelity_ratio_value must be in [0,1], got {fidelity_ratio_value}"
            )
        fidelity_ratio = torch.tensor(
            fidelity_ratio_value,
            dtype=torch.float32,
            device=self.models_processor.device,
        )

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="x_lq",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=tuple(image.shape),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="fidelity_ratio",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=tuple(fidelity_ratio.shape),
            buffer_ptr=fidelity_ratio.data_ptr(),
        )
        io_binding.bind_output(
            name="main_dec",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True

    def run_RestoreFormerPlusPlus(
        self, image: torch.Tensor, output: torch.Tensor
    ) -> bool:
        model_name = "RestoreFormerPlusPlus"
        ort_session = self._get_model_session(model_name)
        if not ort_session:
            return False  # Keep the caller from reading an unwritten output buffer

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=tuple(image.shape),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_output(
            name="2359",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=tuple(output.shape),
            buffer_ptr=output.data_ptr(),
        )
        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, ort_session, io_binding)
        return True
