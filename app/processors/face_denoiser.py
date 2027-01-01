import os
import threading
import gc
import traceback
from typing import TYPE_CHECKING, Any, Dict, Optional, Union
from contextlib import nullcontext
from collections import OrderedDict

import torch
import numpy as np
from torchvision.transforms import v2

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker
    from PIL import Image

from app.processors.utils import faceutil
from app.helpers.miscellaneous import is_file_exists
from app.helpers.downloader import download_file
from app.processors.utils.ref_ldm_kv_embedding import KVExtractor

KV_ALIGNMENT_KEY = "kv_alignment"
KV_ALIGNMENT_VERSION = "ffhq_512_v3_ema"

DENOISER_SCHEDULE_OPTIONS: tuple[str, ...] = (
    "Default",
    "Uniform",
    "Trailing",
    "Log-SNR",
    "Karras",
    "Quad",
)


class FaceDenoiser:
    """
    Handles Diffusion-based Denoiser/Restorer (ReF-LDM) operations.
    Manages DDIM/DDPM mathematical schedules and VAE latent processing.
    """

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ):
        self.models_processor = models_processor
        self.function_worker = function_worker

        # --- KV Extractor State ---
        self.kv_extractor: Optional[KVExtractor] = None
        self.kv_extraction_lock = threading.RLock()

        # Denoiser specific initializations (VR180 feature compatible)
        num_ddpm_timesteps = 1000
        linear_start_val = 0.0015
        linear_end_val = 0.0155
        self.betas_np = self.make_beta_schedule(
            schedule="linear",
            n_timestep=num_ddpm_timesteps,
            linear_start=linear_start_val,
            linear_end=linear_end_val,
        )
        self.alphas_np = 1.0 - self.betas_np
        self.alphas_cumprod_np = np.cumprod(self.alphas_np, axis=0)

        # NOTE: vae_scale_factor=1.0 is intentional for this model's specific VAE configuration
        self.vae_scale_factor = 1.0

        # Cache for DDIM schedule tensors, keyed by (ddim_steps, ddim_eta, device).
        self._ddim_schedule_cache: OrderedDict = OrderedDict()
        self._ddim_cache_lock = threading.Lock()
        self._DDIM_CACHE_MAX = 20

        # Enqueues each frame's Full Restore UNet steps contiguously on RefLDM's
        # shared async CUDA stream so 3+ worker threads do not interleave step-by-step
        # (which causes N-frame convoy bursts followed by pauses on playback).
        # Held only during async GPU kernel submission (~1 ms), never blocking VAE/OSDFace/etc.
        self._full_restore_loop_lock = threading.Lock()

    @staticmethod
    def print_tensor_stats(tensor: torch.Tensor, name: str, enabled: bool = True):
        if not enabled:
            return
        if isinstance(tensor, torch.Tensor):
            if tensor.dtype == torch.uint8:
                tensor_float = tensor.float() / 255.0
                print(
                    f"DEBUG DENOISER STATS for {name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}, min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, mean={tensor_float.mean().item():.4f}, std={tensor_float.std().item():.4f} (stats on [0,1] float)"
                )
            elif tensor.dtype == torch.float16 or tensor.dtype == torch.float32:
                print(
                    f"DEBUG DENOISER STATS for {name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}, min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, mean={tensor.mean().item():.4f}, std={tensor.std().item():.4f}"
                )
            else:
                print(
                    f"DEBUG DENOISER STATS for {name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device} (stats not computed for this dtype)"
                )
        else:
            print(
                f"DEBUG DENOISER STATS for {name}: Not a tensor, type is {type(tensor)}"
            )

    @staticmethod
    def make_beta_schedule(
        schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3
    ) -> np.ndarray:
        if schedule == "linear":
            betas = (
                torch.linspace(
                    linear_start**0.5, linear_end**0.5, n_timestep, dtype=torch.float64
                )
                ** 2
            )
        elif schedule == "cosine":
            timesteps = (
                torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep
                + cosine_s
            )
            alphas = timesteps / (1 + cosine_s) * np.pi / 2  # type: ignore
            alphas = torch.cos(alphas).pow(2)
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = np.clip(betas.numpy(), a_min=0, a_max=0.999)  # type: ignore
        elif schedule == "sqrt_linear":
            betas = torch.linspace(
                linear_start, linear_end, n_timestep, dtype=torch.float64
            )
        elif schedule == "sqrt":
            betas = (
                torch.linspace(
                    linear_start, linear_end, n_timestep, dtype=torch.float64
                )
                ** 0.5
            )
        else:
            raise ValueError(f"schedule '{schedule}' unknown.")
        return betas.numpy() if isinstance(betas, torch.Tensor) else betas

    @staticmethod
    def make_ddim_timesteps(
        ddim_discr_method: str,
        num_ddim_timesteps: int,
        num_ddpm_timesteps: int,
        verbose: bool = True,
    ) -> np.ndarray:
        if ddim_discr_method == "uniform":
            c = num_ddpm_timesteps // num_ddim_timesteps
            if c == 0:
                c = 1
            ddim_timesteps = np.asarray(list(range(0, num_ddpm_timesteps, c)))
        elif ddim_discr_method == "uniform_trailing":
            c = num_ddpm_timesteps // num_ddim_timesteps
            if c == 0:
                c = 1
            ddim_timesteps = np.arange(num_ddpm_timesteps, 0, -c).astype(int)[::-1] - 2
            ddim_timesteps = np.clip(ddim_timesteps, 0, num_ddpm_timesteps - 1)
        elif ddim_discr_method == "quad":
            ddim_timesteps = (
                (np.linspace(0, np.sqrt(num_ddpm_timesteps * 0.8), num_ddim_timesteps))
                ** 2
            ).astype(int)
        else:
            raise NotImplementedError(
                f'There is no ddim discretization method called "{ddim_discr_method}"'
            )

        steps_out = np.unique(ddim_timesteps)
        steps_out.sort()

        if verbose:
            print(f"Selected DDPM timesteps for DDIM sampler (0-indexed): {steps_out}")
        return steps_out

    @staticmethod
    def make_dpm_timesteps(
        num_steps: int,
        alphas_cumprod: np.ndarray,
        t_start: int = 900,
        t_end: int = 1,
    ) -> np.ndarray:
        """Build strictly ascending DDPM indices spaced uniformly in log-SNR (lambda).

        Uniform log-SNR spacing keeps step sizes ``h_k = lambda_{k+1} - lambda_k``
        nearly constant so the DPM-Solver++ (2M) ratio ``1 / (2 * r_k)`` stays near
        ``0.5`` instead of exploding near ``t = 0`` (which causes severe overshoot
        distortion under linear timestep spacing).
        """
        num_ddpm = len(alphas_cumprod)
        hi = max(0, min(int(t_start), num_ddpm - 1))
        lo = max(0, min(int(t_end), hi))
        n = max(1, min(int(num_steps), hi - lo + 1))
        if n == 1:
            return np.array([hi], dtype=np.int64)

        ac = np.clip(alphas_cumprod, 1e-8, 1.0 - 1e-8)
        lambdas = 0.5 * (np.log(ac) - np.log(1.0 - ac))
        lam_grid = np.linspace(lambdas[lo], lambdas[hi], n)
        # Map each target log-SNR to its nearest discrete DDPM index in [lo, hi]
        sub_lambdas = lambdas[lo : hi + 1]
        raw = [lo + int(np.argmin(np.abs(sub_lambdas - l_val))) for l_val in lam_grid]
        steps = np.unique(np.asarray(raw, dtype=np.int64))
        steps.sort()
        return steps

    @staticmethod
    def make_schedule_timesteps(
        schedule: str,
        num_steps: int,
        alphas_cumprod: np.ndarray,
        *,
        t_start: int = 900,
        t_end: int = 1,
        use_dpm2m: bool = False,
        verbose: bool = False,
    ) -> np.ndarray:
        """Build strictly ascending DDPM timestep indices for Full Restore sampling.

        Supported schedules:
        - ``"Default"``: ``"Log-SNR"`` for DPM++ 2M, ``"Uniform"`` for DDIM.
        - ``"Uniform"``: linear spacing across the active timestep range.
        - ``"Trailing"``: top-anchored backward stride (Diffusers trailing / SGM-Uniform).
        - ``"Log-SNR"``: uniform spacing in log-SNR (lambda).
        - ``"Karras"``: EDM sigma-power spacing (rho=7) emphasizing low-noise detail.
        - ``"Quad"``: quadratic spacing concentrating steps toward low noise.
        """
        sched = str(schedule or "Default").strip()
        if sched not in DENOISER_SCHEDULE_OPTIONS:
            sched = "Default"
        if sched == "Default":
            sched = "Log-SNR" if use_dpm2m else "Uniform"

        num_ddpm = len(alphas_cumprod)
        hi = max(0, min(int(t_start), num_ddpm - 1))
        lo = max(0, min(int(t_end), hi))
        n = max(1, min(int(num_steps), hi - lo + 1))
        if n == 1:
            return np.array([hi], dtype=np.int64)

        if sched == "Log-SNR":
            return FaceDenoiser.make_dpm_timesteps(
                num_steps=n,
                alphas_cumprod=alphas_cumprod,
                t_start=hi,
                t_end=lo,
            )

        if sched == "Uniform":
            if not use_dpm2m and hi == 900:
                return FaceDenoiser.make_ddim_timesteps(
                    ddim_discr_method="uniform",
                    num_ddim_timesteps=int(num_steps),
                    num_ddpm_timesteps=num_ddpm,
                    verbose=verbose,
                )
            steps = np.unique(np.round(np.linspace(lo, hi, n)).astype(np.int64))
            steps.sort()
            return steps

        if sched == "Trailing":
            step_ratio = (hi + 1) / float(n)
            raw = np.round(hi - np.arange(n, dtype=np.float64) * step_ratio).astype(
                np.int64
            )
            raw = np.clip(raw, lo, hi)
            steps = np.unique(raw)
            steps.sort()
            return steps

        if sched == "Karras":
            ac = np.clip(alphas_cumprod, 1e-8, 1.0 - 1e-8)
            sigmas = np.sqrt((1.0 - ac) / ac)
            rho = 7.0
            inv_rho = 1.0 / rho
            s_min = float(sigmas[lo])
            s_max = float(sigmas[hi])
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float64)
            sigma_grid = (
                s_min**inv_rho + ramp * (s_max**inv_rho - s_min**inv_rho)
            ) ** rho
            sub_sigmas = sigmas[lo : hi + 1]
            raw = [
                lo + int(np.argmin(np.abs(sub_sigmas - s_val))) for s_val in sigma_grid
            ]
            steps = np.unique(np.asarray(raw, dtype=np.int64))
            steps.sort()
            return steps

        # "Quad": quadratic spacing anchored to [lo, hi]
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float64) ** 2
        raw = np.round(lo + (hi - lo) * ramp).astype(np.int64)
        steps = np.unique(raw)
        steps.sort()
        return steps

    @staticmethod
    def make_ddim_sampling_parameters(
        alphacums: np.ndarray,
        ddim_timesteps: np.ndarray,
        eta: float,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _prev_t = np.concatenate(
            ([-1], ddim_timesteps[:-1])
        )  # Use -1 to signify "before first step"
        _alphas_prev = np.array([alphacums[pt] if pt != -1 else 1.0 for pt in _prev_t])
        _alphas = alphacums[ddim_timesteps]
        sigmas = eta * np.sqrt(
            (1 - _alphas_prev) / (1 - _alphas) * (1 - _alphas / _alphas_prev)
        )
        sigmas = np.nan_to_num(sigmas, nan=0.0)
        return sigmas, _alphas, _alphas_prev

    @staticmethod
    def extract_into_tensor_torch(
        a: torch.Tensor, t: torch.Tensor, x_shape: tuple
    ) -> torch.Tensor:
        # Direct indexing is significantly faster than torch.gather for 1D arrays.
        # .view() maps the memory without allocating a new tensor.
        if t.ndim == 0:
            t = t.unsqueeze(0)
        b = t.shape[0]
        out = a[t.long()]
        return out.view(b, *((1,) * (len(x_shape) - 1)))

    def ensure_denoiser_models_loaded(self):
        """Loads the UNet and VAE models if they are not already loaded.

        Never holds ``model_lock`` across ``load_model()`` calls so concurrent
        loaders/waiters cannot AB-BA deadlock.
        """
        unet_model_name = self.models_processor.main_window.fixed_unet_model_name
        vae_encoder_name = "RefLDMVAEEncoder"
        vae_decoder_name = "RefLDMVAEDecoder"

        for model_name in (unet_model_name, vae_encoder_name, vae_decoder_name):
            if not self.models_processor.models.get(model_name):
                self.models_processor.load_model(model_name)

    def unload_models(self):
        """Unloads the UNet and VAE models."""
        with self.models_processor.model_lock:
            print("[INFO] Unloading denoiser models (UNet, VAEs)...")
            self.models_processor.unload_model(
                self.models_processor.main_window.fixed_unet_model_name
            )
            self.models_processor.unload_model("RefLDMVAEEncoder")
            self.models_processor.unload_model("RefLDMVAEDecoder")

    @torch.no_grad()
    def get_kv_map_for_face(
        self,
        image: Union["Image.Image", torch.Tensor],
        unload_after: bool = True,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Loads the KV Extractor, extracts K/V maps for a single image, and unloads (if requested).
        Callers are responsible for holding kv_extraction_lock around this call.
        """
        kv_map = {}
        try:
            with self.kv_extraction_lock:
                # 1. Load the extractor
                self.ensure_kv_extractor_loaded()

                with self.models_processor.model_lock:
                    extractor = self.kv_extractor

                if extractor is None:
                    raise RuntimeError("KV Extractor model failed to load.")

                # 2. Perform the extraction
                print("[INFO] Extracting K/V from reference image...")
                kv_map = extractor.extract_kv(image)

                print(
                    f"[INFO] Successfully extracted K/V for {len(kv_map)} attention layers."
                )

        except Exception as e:
            print(f"[ERROR] Failed the K/V extraction: {e}")
            import traceback

            traceback.print_exc()
            kv_map = {}  # Return empty map if failed

        finally:
            # 3. Unload the extractor safely based on batching context
            if unload_after:
                self.unload_kv_extractor()

        return kv_map

    def ensure_kv_extractor_loaded(self):
        """
        Guarantees that the KVExtractor (Ref-LDM) model is loaded and ready.
        Downloads the required config and checkpoint files on first use.
        """
        from app.processors.models_data import models_dir, models_list

        base_path = os.path.join(models_dir, "ref-ldm_embedding")
        configs_path = os.path.join(base_path, "configs")
        ckpts_path = os.path.join(base_path, "ckpts")
        os.makedirs(configs_path, exist_ok=True)
        os.makedirs(ckpts_path, exist_ok=True)

        known_hashes = {
            m["model_name"]: m.get("hash")
            for m in models_list
            if isinstance(m, dict) and m.get("model_name")
        }
        ref_ldm_files = {
            "configs/ldm.yaml": (
                "https://raw.githubusercontent.com/Glat0s/ref-ldm-onnx/slim-fast/configs/ldm.yaml",
                None,
            ),
            "configs/refldm.yaml": (
                "https://raw.githubusercontent.com/Glat0s/ref-ldm-onnx/slim-fast/configs/refldm.yaml",
                None,
            ),
            "configs/vqgan.yaml": (
                "https://raw.githubusercontent.com/Glat0s/ref-ldm-onnx/slim-fast/configs/vqgan.yaml",
                None,
            ),
            "ckpts/refldm.ckpt": (
                "https://github.com/ChiWeiHsiao/ref-ldm/releases/download/1.0.0/refldm.ckpt",
                known_hashes.get("RefLdm"),
            ),
            "ckpts/vqgan.ckpt": (
                "https://github.com/ChiWeiHsiao/ref-ldm/releases/download/1.0.0/vqgan.ckpt",
                known_hashes.get("VQGAN"),
            ),
        }

        for rel_path, (url, expected_hash) in ref_ldm_files.items():
            full_path = os.path.join(base_path, rel_path)
            if not is_file_exists(full_path):
                print(
                    f"[INFO] Downloading ReF-LDM file: {os.path.basename(full_path)}..."
                )
                download_file(
                    os.path.basename(full_path), full_path, expected_hash, url
                )

        config_path = os.path.join(configs_path, "refldm.yaml")
        model_path = os.path.join(ckpts_path, "refldm.ckpt")
        vae_path = os.path.join(ckpts_path, "vqgan.ckpt")

        if not all(os.path.exists(p) for p in [config_path, model_path, vae_path]):
            print(
                "[ERROR] ReF-LDM model files not found even after download attempt. Cannot load KV Extractor."
            )
            return

        with self.models_processor.model_lock:
            if self.kv_extractor is not None:
                return  # Already loaded

            try:
                print("[INFO] Loading KV Extractor...")
                self.kv_extractor = KVExtractor(
                    model_config_path=config_path,
                    model_ckpt_path=model_path,
                    vae_ckpt_path=vae_path,
                    device=self.models_processor.device,
                )
                print("[INFO] KV Extractor loaded.")
                # Precompute and persist the fixed upstream zero-latent EMA
                # unconditional K/V once while KVExtractor is loaded on GPU so
                # CFG != 1.0 uses exact ReF-LDM null conditioning without
                # reloading PyTorch at inference time.
                uncond_cache_path = os.path.join(base_path, "uncond_kv_v3_ema.pt")
                if not os.path.isfile(uncond_cache_path) and hasattr(
                    self.kv_extractor, "extract_uncond_kv"
                ):
                    try:
                        uncond_kv = self.kv_extractor.extract_uncond_kv()
                        if uncond_kv:
                            payload = {
                                k: {
                                    "k": v["k"].half(),
                                    "v": v["v"].half(),
                                }
                                for k, v in uncond_kv.items()
                            }
                            tmp_path = f"{uncond_cache_path}.{os.getpid()}.tmp"
                            torch.save({"kv_map": payload}, tmp_path)
                            os.replace(tmp_path, uncond_cache_path)
                            face_restorers = getattr(
                                self.models_processor, "face_restorers", None
                            )
                            if face_restorers is not None and hasattr(
                                face_restorers, "clear_ref_ldm_zero_kv_cache"
                            ):
                                face_restorers.clear_ref_ldm_zero_kv_cache()
                            print(
                                f"[INFO] Cached EMA unconditional K/V to {uncond_cache_path}"
                            )
                    except Exception as uncond_err:
                        print(
                            f"[WARN] Could not cache unconditional K/V: {uncond_err}"
                        )
            except Exception as e:
                print(f"[ERROR] Failed to load KV Extractor: {e}")
                traceback.print_exc()
                self.kv_extractor = None

    def unload_kv_extractor(self, force_immediate=False):
        """Unloads the KVExtractor model and clears associated memory."""
        if not self.models_processor.force_unload_in_progress:
            if self.models_processor.main_window.control.get(
                "KeepModelsAliveToggle", False
            ):
                return

        if not force_immediate and not self.models_processor.force_unload_in_progress:
            vp = getattr(self.models_processor.main_window, "video_processor", None)
            if vp and getattr(vp, "processing", False):
                target_frame = getattr(vp, "current_frame_number", 0) + 1
                with self.models_processor.model_lock:
                    self.models_processor.deferred_unloads["KVExtractor"] = {
                        "type": "kv",
                        "target_frame": target_frame,
                    }
                print(
                    f"[INFO] Smart Unload: Deferring KV Extractor unload after frame {target_frame}"
                )
                return

        extractor_to_release = None
        with self.kv_extraction_lock:
            with self.models_processor.model_lock:
                if self.kv_extractor is not None:
                    print("[INFO] Unloading KV Extractor...")
                    extractor_to_release = self.kv_extractor
                    self.kv_extractor = None

        if extractor_to_release is not None:
            del extractor_to_release
            fw = getattr(self, "function_worker", None)
            if fw is not None and callable(getattr(fw, "safe_empty_cuda_cache", None)):
                fw.safe_empty_cuda_cache(run_gc=True, synchronize=True)
            else:
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()

    @torch.no_grad()
    def apply_denoiser_unet(
        self,
        image_cxhxw_uint8: torch.Tensor,
        reference_kv_map: Optional[Dict[str, Dict[str, torch.Tensor]]],
        use_reference_exclusive_path: bool,
        denoiser_mode: str = "Single Step (Fast)",
        denoiser_single_step_t: int = 1,
        denoiser_ddim_steps: int = 20,
        denoiser_cfg_scale: float = 1.0,
        denoiser_ddim_eta: float = 0.0,
        base_seed: int = 220,
        latent_sharpening_strength: float = 0.0,
        enable_color_correction: bool = True,
        color_mask: Optional[torch.Tensor] = None,
        coarse_grain_reduction: float = 0.0,
        micro_grain_strength: float = 0.0,
        limited_cfg_enabled: bool = False,
        cfg_interval_end: float = 0.6,
        blend_dst: Optional[np.ndarray] = None,
        denoiser_full_restore_t_start: int = 900,
        denoiser_schedule: str = "Default",
    ) -> torch.Tensor:
        """
        Runs the Diffusion-based Denoiser/Restorer (ReF-LDM).
        Supports 'Single Step (Fast)', 'Full Restore (DDIM)', and 'Full Restore (DPM++ 2M)' modes.
        Features NaN-safe DDIM / DPM-Solver++ (2M) scheduling, optional limited-interval CFG,
        reused pre-bound IOBindings, and post-VAE hot-pixel blowout neutralization.
        """
        import math

        # --- CONFIGURATION ---
        ENABLE_PIXEL_SHARPENING: bool = latent_sharpening_strength > 0.0
        PIXEL_SHARPEN_STRENGTH: float = latent_sharpening_strength
        ENABLE_COLOR_MATCH: bool = enable_color_correction
        COARSE_GRAIN_LAMBDA: float = max(0.0, min(1.0, float(coarse_grain_reduction)))
        MICRO_GRAIN_STRENGTH: float = max(0.0, min(1.0, float(micro_grain_strength)))
        LIMITED_CFG_ENABLED: bool = bool(limited_cfg_enabled)
        CFG_INTERVAL_END: float = max(0.1, min(1.0, float(cfg_interval_end)))
        FULL_RESTORE_MODES = ("Full Restore (DDIM)", "Full Restore (DPM++ 2M)")

        DEBUG_DENOISER: bool = os.environ.get("VISOMASTER_DEBUG_DENOISER", "0") == "1"
        unet_model_name: str = self.models_processor.main_window.fixed_unet_model_name
        vae_encoder_name: str = "RefLDMVAEEncoder"
        vae_decoder_name: str = "RefLDMVAEDecoder"

        if DEBUG_DENOISER:
            print(
                f"\n--- Denoiser Pass Start: Mode='{denoiser_mode}', CFG Scale={denoiser_cfg_scale}, "
                f"CoarseReduction={COARSE_GRAIN_LAMBDA}, MicroGrain={MICRO_GRAIN_STRENGTH} ---"
            )
            self.print_tensor_stats(
                image_cxhxw_uint8, "Initial input image_cxhxw_uint8", DEBUG_DENOISER
            )

        self.ensure_denoiser_models_loaded()
        with self.models_processor.model_lock:
            unet_session = self.models_processor.models.get(unet_model_name)
            vae_enc_session = self.models_processor.models.get(vae_encoder_name)
            vae_dec_session = self.models_processor.models.get(vae_decoder_name)

            if not (unet_session and vae_enc_session and vae_dec_session):
                return image_cxhxw_uint8

        kv_tensor_map_for_this_run: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
        if use_reference_exclusive_path and reference_kv_map:
            try:
                target_kv_device = torch.device(self.models_processor.device)
                kv_tensor_map_for_this_run = {}
                for layer, tens_dict in reference_kv_map.items():
                    if not (
                        tens_dict
                        and isinstance(tens_dict.get("k"), torch.Tensor)
                        and isinstance(tens_dict.get("v"), torch.Tensor)
                    ):
                        continue
                    k_t = tens_dict["k"]
                    v_t = tens_dict["v"]
                    # Upload once per denoiser pass if source K/V tensors reside on CPU
                    # (or wrong device/dtype) so DDIM steps never repeat H2D copies.
                    if (
                        k_t.device != target_kv_device
                        or k_t.dtype != torch.float32
                        or not k_t.is_contiguous()
                    ):
                        k_t = k_t.to(
                            device=target_kv_device,
                            dtype=torch.float32,
                            non_blocking=True,
                        ).contiguous()
                    if (
                        v_t.device != target_kv_device
                        or v_t.dtype != torch.float32
                        or not v_t.is_contiguous()
                    ):
                        v_t = v_t.to(
                            device=target_kv_device,
                            dtype=torch.float32,
                            non_blocking=True,
                        ).contiguous()
                    kv_tensor_map_for_this_run[layer] = {"k": k_t, "v": v_t}
            except Exception as e:
                print(f"[ERROR] Denoiser: Error copying K/V map: {e}. Skipping.")
                return image_cxhxw_uint8

        if (
            denoiser_mode in FULL_RESTORE_MODES
            and use_reference_exclusive_path
            and not kv_tensor_map_for_this_run
        ):
            print(
                "[ERROR] Denoiser (Full Restore): Reference K/V tensor file selected for use, but K/V map is empty. Skipping."
            )
            return image_cxhxw_uint8
        if (
            denoiser_mode == "Single Step (Fast)"
            and use_reference_exclusive_path
            and not kv_tensor_map_for_this_run
        ):
            print(
                "[ERROR] Denoiser (Single Step): Reference K/V tensor file selected for use, but K/V map is empty. Skipping."
            )
            return image_cxhxw_uint8

        target_proc_dim: int = 512
        _, h_input, w_input = image_cxhxw_uint8.shape
        if h_input != target_proc_dim or w_input != target_proc_dim:
            orig_512_u8: torch.Tensor = v2.functional.resize(
                image_cxhxw_uint8,
                [target_proc_dim, target_proc_dim],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
        else:
            orig_512_u8 = image_cxhxw_uint8

        did_ffhq_warp = False
        ffhq_tform = None
        fwd_valid_mask: Optional[torch.Tensor] = None
        image_to_process_cxhxw_uint8: torch.Tensor = orig_512_u8
        if (
            blend_dst is not None
            and isinstance(blend_dst, np.ndarray)
            and blend_dst.shape == (5, 2)
            and np.all(np.isfinite(blend_dst))
        ):
            ffhq_kps = getattr(self.models_processor, "FFHQ_kps", None)
            if ffhq_kps is None:
                from app.processors.models_data import FFHQ_KPS

                ffhq_kps = FFHQ_KPS
            ffhq_tform = faceutil.estimate_safe_ffhq_similarity(blend_dst, ffhq_kps)
            if ffhq_tform is not None:
                is_identity_512 = np.allclose(
                    ffhq_tform.params[0:2],
                    np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
                    atol=1e-4,
                )
                if not is_identity_512:
                    m_fwd_np = np.asarray(ffhq_tform.params[0:2], dtype=np.float64)
                    warped_in = faceutil.warp_affine_fast(
                        orig_512_u8.to(dtype=torch.float32, non_blocking=True),
                        m_fwd_np,
                        dsize=(target_proc_dim, target_proc_dim),
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=True,
                    )
                    image_to_process_cxhxw_uint8 = (
                        warped_in.round_().clamp_(0.0, 255.0).to(orig_512_u8.dtype)
                    )
                    del warped_in
                    did_ffhq_warp = True

        h_proc: int = image_to_process_cxhxw_uint8.shape[1]
        w_proc: int = image_to_process_cxhxw_uint8.shape[2]

        # Normalized input tensor in [-1.0, 1.0]
        input_srgb_float_minus1_1: torch.Tensor = (
            image_to_process_cxhxw_uint8.to(
                dtype=torch.float32, copy=True, non_blocking=True
            )
            .mul_(1.0 / 127.5)
            .sub_(1.0)
        )
        image_srgb_float_minus1_1_batched: torch.Tensor = (
            input_srgb_float_minus1_1.unsqueeze(0).contiguous()
        )

        latent_h: int = h_proc // 8
        latent_w: int = w_proc // 8
        encoded_latent_direct_vae_out_bchw: torch.Tensor = torch.empty(
            (1, 8, latent_h, latent_w),
            dtype=torch.float32,
            device=self.models_processor.device,
        ).contiguous()

        if (
            self.function_worker.run_vae_encoder(
                image_srgb_float_minus1_1_batched, encoded_latent_direct_vae_out_bchw
            )
            is False
        ):
            return image_cxhxw_uint8

        lq_latent_x0_scaled_for_unet: torch.Tensor = (
            encoded_latent_direct_vae_out_bchw * self.vae_scale_factor
        )
        del encoded_latent_direct_vae_out_bchw
        del image_srgb_float_minus1_1_batched
        final_denoised_latent_x0_scaled: Optional[torch.Tensor] = None

        false_tensor_for_unet: torch.Tensor = torch.zeros(
            1, dtype=torch.bool, device=self.models_processor.device
        )
        # Denoising passes always have is_ref=False (is_ref=True is only for
        # K/V extraction). Legacy v0.0.1 UNet sessions still expect both flags.
        is_ref_flag_tensor_for_unet: torch.Tensor = false_tensor_for_unet
        if use_reference_exclusive_path:
            actual_use_exclusive_path_tensor_for_unet: torch.Tensor = torch.ones(
                1, dtype=torch.bool, device=self.models_processor.device
            )
        else:
            actual_use_exclusive_path_tensor_for_unet = false_tensor_for_unet

        rng: torch.Generator = torch.Generator(device=self.models_processor.device)
        rng.manual_seed(base_seed)

        # --- PROCESS: Single Step ---
        if denoiser_mode == "Single Step (Fast)":
            rng.manual_seed(base_seed + denoiser_single_step_t)
            noise_sample: torch.Tensor = torch.randn(
                lq_latent_x0_scaled_for_unet.shape,
                device=self.models_processor.device,
                dtype=lq_latent_x0_scaled_for_unet.dtype,
                generator=rng,
            )

            current_t_idx: int = min(
                max(0, denoiser_single_step_t), len(self.alphas_cumprod_np) - 1
            )
            alpha_t_bar_val: float = float(self.alphas_cumprod_np[current_t_idx])

            sqrt_a: float = math.sqrt(alpha_t_bar_val)
            sqrt_one_minus_a: float = math.sqrt(1.0 - alpha_t_bar_val)

            xt_noisy_scaled_8_channel: torch.Tensor = (
                lq_latent_x0_scaled_for_unet * sqrt_a + noise_sample * sqrt_one_minus_a
            )
            unet_input_16_channel: torch.Tensor = torch.cat(
                (xt_noisy_scaled_8_channel, lq_latent_x0_scaled_for_unet), dim=1
            )

            timesteps_tensor_unet: torch.Tensor = torch.full(
                (1,),
                current_t_idx,
                dtype=torch.int64,
                device=self.models_processor.device,
            )

            predicted_noise_from_unet: torch.Tensor = torch.empty(
                (1, 8, latent_h, latent_w),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()

            if (
                self.function_worker.run_ref_ldm_unet(
                    x_noisy_plus_lq_latent=unet_input_16_channel,
                    timesteps_tensor=timesteps_tensor_unet,
                    is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                    use_reference_exclusive_path_globally_tensor=actual_use_exclusive_path_tensor_for_unet,
                    kv_tensor_map=kv_tensor_map_for_this_run,
                    output_unet_tensor=predicted_noise_from_unet,
                )
                is False
            ):
                return image_cxhxw_uint8

            predicted_noise_sanitized: torch.Tensor = torch.nan_to_num(
                predicted_noise_from_unet, nan=0.0, posinf=4.0, neginf=-4.0
            )

            raw_estimated_x0: torch.Tensor = (
                xt_noisy_scaled_8_channel - sqrt_one_minus_a * predicted_noise_sanitized
            ) / max(sqrt_a, 1e-6)

            if COARSE_GRAIN_LAMBDA > 0.0:
                latent_delta: torch.Tensor = (
                    raw_estimated_x0 - lq_latent_x0_scaled_for_unet
                )
                # Soft-clamp uncancelled residual noise spikes to suppress macro-grain
                clamped_delta: torch.Tensor = torch.clamp(latent_delta, -3.2, 3.2)
                effective_delta: torch.Tensor = torch.lerp(
                    latent_delta, clamped_delta, COARSE_GRAIN_LAMBDA
                )
                final_denoised_latent_x0_scaled = (
                    lq_latent_x0_scaled_for_unet + effective_delta
                )
            else:
                final_denoised_latent_x0_scaled = raw_estimated_x0

        # --- PROCESS: Full Restore (DDIM / DPM++ 2M) ---
        elif denoiser_mode in FULL_RESTORE_MODES:
            use_dpm2m: bool = denoiser_mode == "Full Restore (DPM++ 2M)"
            num_ddpm_timesteps: int = self.alphas_cumprod_np.shape[0]
            effective_t_start: int = max(
                1, min(int(denoiser_full_restore_t_start), num_ddpm_timesteps - 1)
            )
            effective_schedule: str = str(denoiser_schedule or "Default").strip()
            if effective_schedule not in DENOISER_SCHEDULE_OPTIONS:
                effective_schedule = "Default"
            ddim_cache_key = (
                "dpm2m" if use_dpm2m else "ddim",
                effective_schedule,
                int(denoiser_ddim_steps),
                0.0 if use_dpm2m else round(float(denoiser_ddim_eta), 6),
                effective_t_start,
                str(self.models_processor.device),
            )
            cached_schedule = None
            ddim_lock = getattr(self, "_ddim_cache_lock", None)
            if ddim_lock is not None:
                with ddim_lock:
                    cached_schedule = self._ddim_schedule_cache.get(ddim_cache_key)
                    if cached_schedule is not None:
                        self._ddim_schedule_cache.move_to_end(ddim_cache_key)

            # Precomputed schedule views (populated from cache or computed once)
            ddim_sqrt_alphas_view: Optional[torch.Tensor] = None
            ddim_inv_sqrt_alphas_view: Optional[torch.Tensor] = None
            ddim_sqrt_alphas_prev_view: Optional[torch.Tensor] = None
            ddim_sigmas_view: Optional[torch.Tensor] = None
            ddim_sqrt_one_minus_alphas_view: Optional[torch.Tensor] = None
            ddim_inv_sqrt_one_minus_alphas_view: Optional[torch.Tensor] = None
            ddim_dir_coeffs_view: Optional[torch.Tensor] = None
            dpm_alpha_view: Optional[torch.Tensor] = None
            dpm_inv_alpha_view: Optional[torch.Tensor] = None
            dpm_sigma_view: Optional[torch.Tensor] = None
            dpm_sigma_ratio_view: Optional[torch.Tensor] = None
            dpm_coeff_x0_view: Optional[torch.Tensor] = None
            dpm_inv_2r_view: Optional[torch.Tensor] = None

            if cached_schedule is not None:
                if use_dpm2m:
                    (
                        dpm_alpha_e,
                        dpm_inv_alpha_e,
                        dpm_sigma_e,
                        dpm_sigma_ratio_e,
                        dpm_coeff_x0_e,
                        dpm_inv_2r_e,
                        ts_gpu_e,
                        time_range_ddpm_indices,
                    ) = cached_schedule
                    dpm_alpha_view = faceutil._cache_wait_and_record(dpm_alpha_e)
                    dpm_inv_alpha_view = faceutil._cache_wait_and_record(
                        dpm_inv_alpha_e
                    )
                    dpm_sigma_view = faceutil._cache_wait_and_record(dpm_sigma_e)
                    dpm_sigma_ratio_view = faceutil._cache_wait_and_record(
                        dpm_sigma_ratio_e
                    )
                    dpm_coeff_x0_view = faceutil._cache_wait_and_record(dpm_coeff_x0_e)
                    dpm_inv_2r_view = faceutil._cache_wait_and_record(dpm_inv_2r_e)
                    timesteps_gpu = faceutil._cache_wait_and_record(ts_gpu_e)
                else:
                    (
                        sqrt_a_e,
                        inv_sqrt_a_e,
                        sqrt_a_prev_e,
                        sigmas_e,
                        sqrt_one_minus_e,
                        inv_sqrt_one_minus_e,
                        dir_coeffs_e,
                        ts_gpu_e,
                        time_range_ddpm_indices,
                    ) = cached_schedule
                    ddim_sqrt_alphas_view = faceutil._cache_wait_and_record(sqrt_a_e)
                    ddim_inv_sqrt_alphas_view = faceutil._cache_wait_and_record(
                        inv_sqrt_a_e
                    )
                    ddim_sqrt_alphas_prev_view = faceutil._cache_wait_and_record(
                        sqrt_a_prev_e
                    )
                    ddim_sigmas_view = faceutil._cache_wait_and_record(sigmas_e)
                    ddim_sqrt_one_minus_alphas_view = faceutil._cache_wait_and_record(
                        sqrt_one_minus_e
                    )
                    ddim_inv_sqrt_one_minus_alphas_view = (
                        faceutil._cache_wait_and_record(inv_sqrt_one_minus_e)
                    )
                    ddim_dir_coeffs_view = faceutil._cache_wait_and_record(dir_coeffs_e)
                    timesteps_gpu = faceutil._cache_wait_and_record(ts_gpu_e)
            elif use_dpm2m:
                _dpm_asc_np: np.ndarray = self.make_schedule_timesteps(
                    schedule=effective_schedule,
                    num_steps=denoiser_ddim_steps,
                    alphas_cumprod=self.alphas_cumprod_np,
                    t_start=effective_t_start,
                    use_dpm2m=True,
                    verbose=DEBUG_DENOISER,
                )
                time_range_ddpm_indices = np.flip(_dpm_asc_np).copy()
                n_steps = len(time_range_ddpm_indices)
                alphas_bar = np.clip(
                    self.alphas_cumprod_np[time_range_ddpm_indices], 1e-8, 1.0 - 1e-8
                )
                alpha_np = np.sqrt(alphas_bar)
                sigma_np = np.sqrt(np.clip(1.0 - alphas_bar, 1e-8, 1.0))
                lambda_np = np.log(alpha_np) - np.log(sigma_np)

                sigma_ratio_np = np.ones(n_steps, dtype=np.float64)
                coeff_x0_np = np.zeros(n_steps, dtype=np.float64)
                inv_2r_np = np.zeros(n_steps, dtype=np.float64)
                lower_order_final = n_steps < 15
                for k in range(n_steps - 1):
                    h_k = float(lambda_np[k + 1] - lambda_np[k])
                    sigma_ratio_np[k] = float(sigma_np[k + 1] / max(sigma_np[k], 1e-8))
                    # -alpha_{t+1} * (exp(-h_k) - 1) = alpha_{t+1} * (-expm1(-h_k))
                    coeff_x0_np[k] = float(-alpha_np[k + 1] * math.expm1(-h_k))
                    is_final_transition = k == (n_steps - 2)
                    if k >= 1 and not (lower_order_final and is_final_transition):
                        h_prev = float(lambda_np[k] - lambda_np[k - 1])
                        r_k = h_prev / max(h_k, 1e-8)
                        inv_2r_val = (1.0 / (2.0 * r_k)) if r_k > 1e-6 else 0.0
                        # Cap extrapolation factor to prevent discrete-grid overshoot
                        inv_2r_np[k] = min(inv_2r_val, 0.55)

                view_shape_dpm: tuple[int, int, int, int] = (-1, 1, 1, 1)
                dev = self.models_processor.device
                dpm_alpha_view = (
                    torch.from_numpy(alpha_np)
                    .float()
                    .to(dev, non_blocking=True)
                    .view(view_shape_dpm)
                )
                dpm_inv_alpha_view = (
                    torch.from_numpy(1.0 / np.clip(alpha_np, 1e-8, None))
                    .float()
                    .to(dev, non_blocking=True)
                    .view(view_shape_dpm)
                )
                dpm_sigma_view = (
                    torch.from_numpy(sigma_np)
                    .float()
                    .to(dev, non_blocking=True)
                    .view(view_shape_dpm)
                )
                dpm_sigma_ratio_view = (
                    torch.from_numpy(sigma_ratio_np)
                    .float()
                    .to(dev, non_blocking=True)
                    .view(view_shape_dpm)
                )
                dpm_coeff_x0_view = (
                    torch.from_numpy(coeff_x0_np)
                    .float()
                    .to(dev, non_blocking=True)
                    .view(view_shape_dpm)
                )
                dpm_inv_2r_view = (
                    torch.from_numpy(inv_2r_np)
                    .float()
                    .to(dev, non_blocking=True)
                    .view(view_shape_dpm)
                )
                timesteps_gpu = torch.from_numpy(
                    time_range_ddpm_indices.astype(np.int64)
                ).to(dev, non_blocking=True)

                if ddim_lock is not None:
                    dpm_entry = (
                        faceutil._cache_record_ready(dpm_alpha_view),
                        faceutil._cache_record_ready(dpm_inv_alpha_view),
                        faceutil._cache_record_ready(dpm_sigma_view),
                        faceutil._cache_record_ready(dpm_sigma_ratio_view),
                        faceutil._cache_record_ready(dpm_coeff_x0_view),
                        faceutil._cache_record_ready(dpm_inv_2r_view),
                        faceutil._cache_record_ready(timesteps_gpu),
                        time_range_ddpm_indices,
                    )
                    with ddim_lock:
                        if len(self._ddim_schedule_cache) >= self._DDIM_CACHE_MAX:
                            self._ddim_schedule_cache.popitem(last=False)
                        self._ddim_schedule_cache[ddim_cache_key] = dpm_entry
            else:
                if (
                    effective_schedule in ("Default", "Uniform")
                    and effective_t_start == 900
                ):
                    _ddim_raw_ddpm_timesteps_np: np.ndarray = self.make_ddim_timesteps(
                        ddim_discr_method="uniform",
                        num_ddim_timesteps=max(1, int(denoiser_ddim_steps)),
                        num_ddpm_timesteps=num_ddpm_timesteps,
                        verbose=DEBUG_DENOISER,
                    )
                else:
                    _ddim_raw_ddpm_timesteps_np = self.make_schedule_timesteps(
                        schedule=effective_schedule,
                        num_steps=denoiser_ddim_steps,
                        alphas_cumprod=self.alphas_cumprod_np,
                        t_start=effective_t_start,
                        use_dpm2m=False,
                        verbose=DEBUG_DENOISER,
                    )
                _ddim_sigmas_np, _ddim_alphas_np, _ddim_alphas_prev_np = (
                    self.make_ddim_sampling_parameters(
                        alphacums=self.alphas_cumprod_np,
                        ddim_timesteps=_ddim_raw_ddpm_timesteps_np,
                        eta=denoiser_ddim_eta,
                        verbose=DEBUG_DENOISER,
                    )
                )

                dev = self.models_processor.device
                ddim_sigmas: torch.Tensor = (
                    torch.from_numpy(_ddim_sigmas_np).float().to(dev, non_blocking=True)
                )
                ddim_alphas: torch.Tensor = (
                    torch.from_numpy(_ddim_alphas_np).float().to(dev, non_blocking=True)
                )
                ddim_alphas_prev: torch.Tensor = (
                    torch.from_numpy(_ddim_alphas_prev_np)
                    .float()
                    .to(dev, non_blocking=True)
                )

                ddim_sqrt_alphas = torch.sqrt(ddim_alphas).clamp(min=1e-8)
                ddim_inv_sqrt_alphas = 1.0 / ddim_sqrt_alphas
                ddim_sqrt_alphas_prev = torch.sqrt(ddim_alphas_prev)
                ddim_sqrt_one_minus_alphas: torch.Tensor = torch.sqrt(
                    torch.clamp(1.0 - ddim_alphas, min=0.0)
                )
                ddim_inv_sqrt_one_minus_alphas = 1.0 / ddim_sqrt_one_minus_alphas.clamp(
                    min=1e-8
                )
                ddim_dir_coeffs = torch.sqrt(
                    torch.clamp(1.0 - ddim_alphas_prev - ddim_sigmas**2, min=1e-8)
                )

                # --- OPTIMIZATION: Pre-view schedule tensors for O(1) direct indexing ---
                # Reshape to (N, 1, 1, 1) so PyTorch automatically broadcasts to (1, 8, H, W)
                view_shape: tuple[int, int, int, int] = (-1, 1, 1, 1)
                ddim_sqrt_alphas_view = ddim_sqrt_alphas.view(view_shape)
                ddim_inv_sqrt_alphas_view = ddim_inv_sqrt_alphas.view(view_shape)
                ddim_sqrt_alphas_prev_view = ddim_sqrt_alphas_prev.view(view_shape)
                ddim_sigmas_view = ddim_sigmas.view(view_shape)
                ddim_sqrt_one_minus_alphas_view = ddim_sqrt_one_minus_alphas.view(
                    view_shape
                )
                ddim_inv_sqrt_one_minus_alphas_view = (
                    ddim_inv_sqrt_one_minus_alphas.view(view_shape)
                )
                ddim_dir_coeffs_view = ddim_dir_coeffs.view(view_shape)
                time_range_ddpm_indices = np.flip(_ddim_raw_ddpm_timesteps_np).copy()
                timesteps_gpu = torch.from_numpy(
                    time_range_ddpm_indices.astype(np.int64)
                ).to(dev, non_blocking=True)

                if ddim_lock is not None:
                    ddim_entry = (
                        faceutil._cache_record_ready(ddim_sqrt_alphas_view),
                        faceutil._cache_record_ready(ddim_inv_sqrt_alphas_view),
                        faceutil._cache_record_ready(ddim_sqrt_alphas_prev_view),
                        faceutil._cache_record_ready(ddim_sigmas_view),
                        faceutil._cache_record_ready(ddim_sqrt_one_minus_alphas_view),
                        faceutil._cache_record_ready(
                            ddim_inv_sqrt_one_minus_alphas_view
                        ),
                        faceutil._cache_record_ready(ddim_dir_coeffs_view),
                        faceutil._cache_record_ready(timesteps_gpu),
                        time_range_ddpm_indices,
                    )
                    with ddim_lock:
                        if len(self._ddim_schedule_cache) >= self._DDIM_CACHE_MAX:
                            self._ddim_schedule_cache.popitem(last=False)
                        self._ddim_schedule_cache[ddim_cache_key] = ddim_entry

            total_steps: int = len(time_range_ddpm_indices)
            cfg_active_steps: int = (
                max(1, min(total_steps, int(round(total_steps * CFG_INTERVAL_END))))
                if LIMITED_CFG_ENABLED
                else total_steps
            )

            noise_init: torch.Tensor = torch.randn(
                lq_latent_x0_scaled_for_unet.shape,
                device=self.models_processor.device,
                dtype=lq_latent_x0_scaled_for_unet.dtype,
                generator=rng,
            )

            if effective_t_start < 900:
                init_step_idx: int = int(time_range_ddpm_indices[0])
                init_alpha_val: float = float(self.alphas_cumprod_np[init_step_idx])
                init_sqrt_a: float = math.sqrt(init_alpha_val)
                init_sqrt_one_minus_a: float = math.sqrt(max(0.0, 1.0 - init_alpha_val))
                current_latent_xt_scaled = (
                    lq_latent_x0_scaled_for_unet * init_sqrt_a
                    + noise_init * init_sqrt_one_minus_a
                )
            elif COARSE_GRAIN_LAMBDA > 0.0:
                init_step_idx = int(time_range_ddpm_indices[0])
                init_alpha_val = float(self.alphas_cumprod_np[init_step_idx])
                init_sqrt_a = math.sqrt(init_alpha_val)
                init_sqrt_one_minus_a = math.sqrt(1.0 - init_alpha_val)
                sdedit_init: torch.Tensor = (
                    lq_latent_x0_scaled_for_unet * init_sqrt_a
                    + noise_init * init_sqrt_one_minus_a
                )
                current_latent_xt_scaled = torch.lerp(
                    noise_init, sdedit_init, COARSE_GRAIN_LAMBDA
                )
            else:
                current_latent_xt_scaled = noise_init

            pred_x0_scaled_current_step: torch.Tensor = torch.empty_like(
                lq_latent_x0_scaled_for_unet
            )
            prev_pred_x0_dpm: Optional[torch.Tensor] = None
            ts_unet: torch.Tensor = torch.empty(
                (1,), dtype=torch.int64, device=self.models_processor.device
            )
            e_t_cond: torch.Tensor = torch.empty_like(lq_latent_x0_scaled_for_unet)
            e_t_uncond: Optional[torch.Tensor] = (
                torch.empty_like(lq_latent_x0_scaled_for_unet)
                if denoiser_cfg_scale != 1.0 and kv_tensor_map_for_this_run is not None
                else None
            )
            noise_ddim_buffer: Optional[torch.Tensor] = (
                torch.empty_like(lq_latent_x0_scaled_for_unet)
                if (not use_dpm2m and denoiser_ddim_eta > 0.0)
                else None
            )

            # Pre-allocate the 16-channel UNet input buffer once.
            ddim_unet_input_16_channel: torch.Tensor = torch.empty(
                (1, 16, latent_h, latent_w),
                dtype=torch.float32,
                device=self.models_processor.device,
            ).contiguous()

            # The condition (LQ image) remains static. Write it to channels 8-15 once.
            ddim_unet_input_16_channel[:, 8:16] = lq_latent_x0_scaled_for_unet

            # Intermediate early-step pred_x0 bound: wide enough that high-sigma
            # steps (t near 999) are not compressed toward zero (which washes out
            # shadows/chroma), while still arresting numerical blowup. Final
            # decoded latent is clamped to +/-3.5 prior to VQGAN decode.
            LATENT_DYNAMIC_BOUND: float = 6.0

            # Pre-format external K/V tensors and pre-bind local cond/uncond IOBinding
            # instances ONCE for the entire sampling loop. Because all input/output buffers
            # are updated in-place and run_ref_ldm_unet verifies ``ort_session is
            # prebound_session``, this eliminates 37 per-step Python bindings while
            # remaining safe across concurrent workers and mid-loop session reloads.
            prepared_kv_for_loop = None
            cond_prebound_io = None
            uncond_prebound_io = None
            prebound_keep_alive: list[torch.Tensor] = []
            _unet_name = getattr(
                getattr(self.models_processor, "main_window", None),
                "fixed_unet_model_name",
                None,
            )
            _unet_sess = (
                self.models_processor.models.get(_unet_name) if _unet_name else None
            )
            _fr = getattr(self.function_worker, "face_restorers", None)
            if _unet_sess is not None and _fr is not None:
                if hasattr(_fr, "prepare_ref_ldm_kv_tensors"):
                    try:
                        prepared_kv_for_loop = _fr.prepare_ref_ldm_kv_tensors(
                            _unet_sess,
                            kv_tensor_map_for_this_run,
                            self.models_processor.device,
                        )
                    except Exception:
                        prepared_kv_for_loop = None
                if (
                    prepared_kv_for_loop is not None
                    and hasattr(_fr, "build_ref_ldm_unet_iobinding")
                    and hasattr(_unet_sess, "io_binding")
                ):
                    try:
                        cond_prebound_io, cond_ka = _fr.build_ref_ldm_unet_iobinding(
                            _unet_sess,
                            x_noisy_plus_lq_latent=ddim_unet_input_16_channel,
                            timesteps_tensor=ts_unet,
                            is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                            use_reference_exclusive_path_globally_tensor=actual_use_exclusive_path_tensor_for_unet,
                            prepared_kv_tensors=prepared_kv_for_loop,
                            output_unet_tensor=e_t_cond,
                        )
                        prebound_keep_alive.extend(cond_ka)
                        if e_t_uncond is not None:
                            (
                                uncond_prebound_io,
                                uncond_ka,
                            ) = _fr.build_ref_ldm_unet_iobinding(
                                _unet_sess,
                                x_noisy_plus_lq_latent=ddim_unet_input_16_channel,
                                timesteps_tensor=ts_unet,
                                is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                                use_reference_exclusive_path_globally_tensor=false_tensor_for_unet,
                                prepared_kv_tensors={},
                                output_unet_tensor=e_t_uncond,
                            )
                            prebound_keep_alive.extend(uncond_ka)
                    except Exception:
                        cond_prebound_io = None
                        uncond_prebound_io = None
                        prebound_keep_alive.clear()

            def _call_unet_step(
                *,
                exclusive_flag: torch.Tensor,
                kv_map: Optional[Dict],
                output_tensor: torch.Tensor,
                prepared_kv: Optional[Dict[str, torch.Tensor]],
                prebound_io: Any = None,
            ) -> bool:
                if prebound_io is not None and _unet_sess is not None:
                    try:
                        return bool(
                            self.function_worker.run_ref_ldm_unet(
                                x_noisy_plus_lq_latent=ddim_unet_input_16_channel,
                                timesteps_tensor=ts_unet,
                                is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                                use_reference_exclusive_path_globally_tensor=exclusive_flag,
                                kv_tensor_map=kv_map,
                                output_unet_tensor=output_tensor,
                                prepared_kv_tensors=prepared_kv,
                                prebound_io_binding=prebound_io,
                                prebound_session=_unet_sess,
                            )
                        )
                    except TypeError:
                        pass
                if prepared_kv is not None:
                    try:
                        return bool(
                            self.function_worker.run_ref_ldm_unet(
                                x_noisy_plus_lq_latent=ddim_unet_input_16_channel,
                                timesteps_tensor=ts_unet,
                                is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                                use_reference_exclusive_path_globally_tensor=exclusive_flag,
                                kv_tensor_map=kv_map,
                                output_unet_tensor=output_tensor,
                                prepared_kv_tensors=prepared_kv,
                            )
                        )
                    except TypeError:
                        pass
                return bool(
                    self.function_worker.run_ref_ldm_unet(
                        x_noisy_plus_lq_latent=ddim_unet_input_16_channel,
                        timesteps_tensor=ts_unet,
                        is_ref_flag_tensor=is_ref_flag_tensor_for_unet,
                        use_reference_exclusive_path_globally_tensor=exclusive_flag,
                        kv_tensor_map=kv_map,
                        output_unet_tensor=output_tensor,
                    )
                )

            last_step_idx: int = total_steps - 1
            _loop_lock = getattr(self, "_full_restore_loop_lock", None)
            with _loop_lock if _loop_lock is not None else nullcontext():
                for i in range(total_steps):
                    ts_unet.copy_(timesteps_gpu[i : i + 1], non_blocking=True)
                    # Update only the dynamic noisy channels (0-7) in-place.
                    ddim_unet_input_16_channel[:, :8] = current_latent_xt_scaled

                    if (
                        _call_unet_step(
                            exclusive_flag=actual_use_exclusive_path_tensor_for_unet,
                            kv_map=kv_tensor_map_for_this_run,
                            output_tensor=e_t_cond,
                            prepared_kv=prepared_kv_for_loop,
                            prebound_io=cond_prebound_io,
                        )
                        is False
                    ):
                        return image_cxhxw_uint8

                    if (
                        denoiser_cfg_scale != 1.0
                        and e_t_uncond is not None
                        and i < cfg_active_steps
                    ):
                        # We re-use ddim_unet_input_16_channel directly.
                        if (
                            _call_unet_step(
                                exclusive_flag=false_tensor_for_unet,
                                kv_map=None,
                                output_tensor=e_t_uncond,
                                prepared_kv={},
                                prebound_io=uncond_prebound_io,
                            )
                            is False
                        ):
                            return image_cxhxw_uint8

                        # Sanitized CFG delta calculation to prevent contrast runaway
                        cond_clean = torch.nan_to_num(
                            e_t_cond, nan=0.0, posinf=3.5, neginf=-3.5
                        )
                        uncond_clean = torch.nan_to_num(
                            e_t_uncond, nan=0.0, posinf=3.5, neginf=-3.5
                        )
                        cfg_diff = torch.clamp(cond_clean - uncond_clean, -4.0, 4.0)
                        e_t = uncond_clean + cfg_diff * denoiser_cfg_scale
                    else:
                        e_t = torch.nan_to_num(
                            e_t_cond, nan=0.0, posinf=3.5, neginf=-3.5
                        )

                    if use_dpm2m:
                        assert dpm_inv_alpha_view is not None
                        assert dpm_sigma_view is not None
                        assert dpm_sigma_ratio_view is not None
                        assert dpm_coeff_x0_view is not None
                        assert dpm_inv_2r_view is not None

                        pred_x0_raw = (
                            current_latent_xt_scaled - dpm_sigma_view[i] * e_t
                        ) * dpm_inv_alpha_view[i]
                        pred_x0_scaled_current_step = torch.nan_to_num(
                            pred_x0_raw,
                            nan=0.0,
                            posinf=LATENT_DYNAMIC_BOUND,
                            neginf=-LATENT_DYNAMIC_BOUND,
                        ).clamp_(-LATENT_DYNAMIC_BOUND, LATENT_DYNAMIC_BOUND)

                        if i < last_step_idx:
                            if prev_pred_x0_dpm is None:
                                d_t = pred_x0_scaled_current_step
                            else:
                                inv_2r = dpm_inv_2r_view[i]
                                d_t = (
                                    pred_x0_scaled_current_step
                                    + inv_2r
                                    * (pred_x0_scaled_current_step - prev_pred_x0_dpm)
                                ).clamp_(-LATENT_DYNAMIC_BOUND, LATENT_DYNAMIC_BOUND)

                            current_latent_xt_scaled = torch.nan_to_num(
                                dpm_sigma_ratio_view[i] * current_latent_xt_scaled
                                + dpm_coeff_x0_view[i] * d_t,
                                nan=0.0,
                                posinf=LATENT_DYNAMIC_BOUND,
                                neginf=-LATENT_DYNAMIC_BOUND,
                            )
                            prev_pred_x0_dpm = pred_x0_scaled_current_step
                    else:
                        assert ddim_sqrt_alphas_view is not None
                        assert ddim_inv_sqrt_alphas_view is not None
                        assert ddim_sqrt_alphas_prev_view is not None
                        assert ddim_sigmas_view is not None
                        assert ddim_sqrt_one_minus_alphas_view is not None
                        assert ddim_inv_sqrt_one_minus_alphas_view is not None
                        assert ddim_dir_coeffs_view is not None

                        index_for_schedules: int = last_step_idx - i
                        sqrt_a_t = ddim_sqrt_alphas_view[index_for_schedules]
                        sqrt_one_minus_a_t = ddim_sqrt_one_minus_alphas_view[
                            index_for_schedules
                        ]

                        pred_x0_raw = (
                            current_latent_xt_scaled - sqrt_one_minus_a_t * e_t
                        ) * ddim_inv_sqrt_alphas_view[index_for_schedules]

                        # Arrest early-step division explosion and sanitize NaNs
                        pred_x0_scaled_current_step = torch.nan_to_num(
                            pred_x0_raw,
                            nan=0.0,
                            posinf=LATENT_DYNAMIC_BOUND,
                            neginf=-LATENT_DYNAMIC_BOUND,
                        ).clamp_(-LATENT_DYNAMIC_BOUND, LATENT_DYNAMIC_BOUND)

                        if i < last_step_idx:
                            e_t_consistent = (
                                current_latent_xt_scaled
                                - sqrt_a_t * pred_x0_scaled_current_step
                            ) * ddim_inv_sqrt_one_minus_alphas_view[index_for_schedules]

                            dir_xt = ddim_dir_coeffs_view[
                                index_for_schedules
                            ] * torch.nan_to_num(
                                e_t_consistent, nan=0.0, posinf=3.5, neginf=-3.5
                            )

                            if noise_ddim_buffer is not None:
                                noise_ddim_buffer.normal_(generator=rng)
                                noise_ddim = (
                                    ddim_sigmas_view[index_for_schedules]
                                    * noise_ddim_buffer
                                )
                            else:
                                noise_ddim = 0.0

                            current_latent_xt_scaled = torch.nan_to_num(
                                ddim_sqrt_alphas_prev_view[index_for_schedules]
                                * pred_x0_scaled_current_step
                                + dir_xt
                                + noise_ddim,
                                nan=0.0,
                                posinf=LATENT_DYNAMIC_BOUND,
                                neginf=-LATENT_DYNAMIC_BOUND,
                            )

            del cond_prebound_io, uncond_prebound_io, prebound_keep_alive

            if COARSE_GRAIN_LAMBDA > 0.0:
                latent_delta_ddim: torch.Tensor = (
                    pred_x0_scaled_current_step - lq_latent_x0_scaled_for_unet
                )
                clamped_delta_ddim: torch.Tensor = torch.clamp(
                    latent_delta_ddim, -3.2, 3.2
                )
                effective_delta_ddim: torch.Tensor = torch.lerp(
                    latent_delta_ddim, clamped_delta_ddim, COARSE_GRAIN_LAMBDA
                )
                final_denoised_latent_x0_scaled = (
                    lq_latent_x0_scaled_for_unet + effective_delta_ddim
                )
            else:
                final_denoised_latent_x0_scaled = pred_x0_scaled_current_step
        else:
            print(
                f"[ERROR] Denoiser: Unknown mode '{denoiser_mode}'. Skipping denoiser pass."
            )
            return image_cxhxw_uint8

        if final_denoised_latent_x0_scaled is None:
            return image_cxhxw_uint8

        # Hard safety clamp on final latent prior to VAE decode
        final_latent_sanitized: torch.Tensor = torch.nan_to_num(
            final_denoised_latent_x0_scaled / self.vae_scale_factor,
            nan=0.0,
            posinf=3.5,
            neginf=-3.5,
        ).clamp_(-3.5, 3.5)

        del final_denoised_latent_x0_scaled

        decoded_image_normalized_bchw: torch.Tensor = torch.empty(
            (1, 3, h_proc, w_proc),
            dtype=torch.float32,
            device=self.models_processor.device,
        ).contiguous()

        if (
            self.function_worker.run_vae_decoder(
                final_latent_sanitized, decoded_image_normalized_bchw
            )
            is False
        ):
            return image_cxhxw_uint8
        del final_latent_sanitized

        # --- POST-DECODER HOT-PIXEL & NAN NEUTRALIZATION ---
        # Eliminate any raw NaN or Inf created by VAE FP16 attention/GroupNorm overflow
        decoded_image_normalized_bchw = torch.nan_to_num(
            decoded_image_normalized_bchw, nan=0.0, posinf=1.0, neginf=-1.0
        )

        # Linearly clamp decoded VQGAN output into [-1, 1] (ReF-LDM VQGAN has
        # tanh_out=False and outputs directly in [-1, 1]; applying tanh() crushed
        # skin red highlights nonlinearly and caused color drift).
        decoded_image_normalized_bchw.clamp_(-1.0, 1.0)
        image_after_postproc_float_0_1: torch.Tensor = (
            decoded_image_normalized_bchw.squeeze(0)
            .add_(1.0)
            .mul_(0.5)
            .clamp_(0.0, 1.0)
        )

        # Cavity Hot-Spot Neutralization:
        # Replaces any runaway pixel blowout where output is bright (>0.75) but original input
        # is deep cavity shadow (<0.20), such as nostril interiors or dark tear ducts.
        input_ref_float_0_1: torch.Tensor = image_to_process_cxhxw_uint8.to(
            device=image_after_postproc_float_0_1.device,
            dtype=torch.float32,
            non_blocking=True,
        ) * (1.0 / 255.0)
        input_luma: torch.Tensor = (
            0.299 * input_ref_float_0_1[0:1]
            + 0.587 * input_ref_float_0_1[1:2]
            + 0.114 * input_ref_float_0_1[2:3]
        )
        output_luma: torch.Tensor = (
            0.299 * image_after_postproc_float_0_1[0:1]
            + 0.587 * image_after_postproc_float_0_1[1:2]
            + 0.114 * image_after_postproc_float_0_1[2:3]
        )

        hot_spot_mask: torch.Tensor = (input_luma < 0.20) & (output_luma > 0.75)
        image_after_postproc_float_0_1 = torch.where(
            hot_spot_mask.expand_as(image_after_postproc_float_0_1),
            input_ref_float_0_1,
            image_after_postproc_float_0_1,
        )

        # --- COLOR MATCHING BLOCK (in FFHQ space, masked against border stripes) ---
        if ENABLE_COLOR_MATCH:
            # Spatial low-frequency LAB color anchor for pixel-aligned denoising:
            # preserves the denoiser's high-frequency detail while locking local
            # chroma (eyes, lips, skin) and broad luminance to the input face.
            ref_tensor: torch.Tensor = image_to_process_cxhxw_uint8.to(
                device=image_after_postproc_float_0_1.device,
                non_blocking=True,
            )
            res_tensor: torch.Tensor = image_after_postproc_float_0_1 * 255.0
            if did_ffhq_warp and ffhq_tform is not None:
                ones_fwd = torch.zeros(
                    (1, target_proc_dim, target_proc_dim),
                    dtype=torch.float32,
                    device=image_after_postproc_float_0_1.device,
                )
                ones_fwd[:, 1:-1, 1:-1] = 1.0
                fwd_valid_mask = faceutil.warp_affine_fast(
                    ones_fwd,
                    np.asarray(ffhq_tform.params[0:2], dtype=np.float64),
                    dsize=(target_proc_dim, target_proc_dim),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                ).clamp_(0.0, 1.0)
                del ones_fwd

            try:
                matched_result: torch.Tensor = (
                    faceutil.apply_local_lab_color_correction(
                        ref_tensor,
                        res_tensor,
                        100.0,
                        chroma_sigma=10.0,
                        luma_sigma=40.0,
                        valid_mask=fwd_valid_mask,
                    )
                )
                image_after_postproc_float_0_1 = matched_result / 255.0
            except Exception as e:
                print(f"[WARN] Denoiser Color matching execution failed: {e}")

        if fwd_valid_mask is not None:
            del fwd_valid_mask
            fwd_valid_mask = None

        # --- INVERSE FFHQ UNWARP IN FLOAT32 [0, 1] (BEFORE SHARPENING & MICRO-GRAIN) ---
        if did_ffhq_warp and ffhq_tform is not None:
            m_inv_np = np.asarray(ffhq_tform.inverse.params[0:2], dtype=np.float64)
            unwarped_f = faceutil.warp_affine_fast(
                image_after_postproc_float_0_1,
                m_inv_np,
                dsize=(target_proc_dim, target_proc_dim),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            valid_mask = faceutil.build_feathered_warp_valid_mask(
                target_proc_dim,
                target_proc_dim,
                m_inv_np,
                (target_proc_dim, target_proc_dim),
                inset=2,
                feather=8,
                device=unwarped_f.device,
            )
            orig_512_f01 = orig_512_u8.to(
                device=unwarped_f.device,
                dtype=torch.float32,
                non_blocking=True,
            ) * (1.0 / 255.0)
            image_after_postproc_float_0_1 = torch.lerp(
                orig_512_f01, unwarped_f, valid_mask
            ).clamp_(0.0, 1.0)
            del unwarped_f, valid_mask, orig_512_f01

        # --- PIXEL SHARPENING (Crop Space, With Controllable Amplitude Coring) ---
        if ENABLE_PIXEL_SHARPENING:
            blurred: torch.Tensor = v2.functional.gaussian_blur(
                image_after_postproc_float_0_1.unsqueeze(0), [3, 3], [0.8, 0.8]
            ).squeeze(0)
            raw_detail: torch.Tensor = image_after_postproc_float_0_1 - blurred

            if COARSE_GRAIN_LAMBDA > 0.0:
                coring_gate: torch.Tensor = torch.clamp(
                    (torch.abs(raw_detail) - 0.008) / 0.025, 0.0, 1.0
                )
                gated_detail: torch.Tensor = raw_detail * coring_gate
                effective_detail: torch.Tensor = torch.lerp(
                    raw_detail, gated_detail, COARSE_GRAIN_LAMBDA
                )
            else:
                effective_detail = raw_detail

            image_after_postproc_float_0_1 = (
                image_after_postproc_float_0_1
                + effective_detail * PIXEL_SHARPEN_STRENGTH
            ).clamp_(0.0, 1.0)

        # --- POST-VAE SUB-PIXEL MICRO-GRAIN SYNTHESIS FILTER (Crop Space) ---
        if MICRO_GRAIN_STRENGTH > 0.0:
            # Monochromatic sub-pixel noise on GPU
            grain_noise: torch.Tensor = torch.randn(
                (1, 1, h_proc, w_proc),
                device=image_after_postproc_float_0_1.device,
                dtype=torch.float32,
                generator=rng,
            )
            # Slight spatial shaping gives natural film/pore structure rather than raw salt-and-pepper noise
            grain_shaped: torch.Tensor = v2.functional.gaussian_blur(
                grain_noise, kernel_size=[3, 3], sigma=[0.5, 0.5]
            ).squeeze(0)

            # Rec.709 Luminance Response: grain naturally appears in midtones, fading out in crushed darks and highlights
            luma: torch.Tensor = (
                0.2126 * image_after_postproc_float_0_1[0:1]
                + 0.7152 * image_after_postproc_float_0_1[1:2]
                + 0.0722 * image_after_postproc_float_0_1[2:3]
            )
            luma_gate: torch.Tensor = torch.clamp(4.0 * luma * (1.0 - luma), 0.0, 1.0)

            grain_delta: torch.Tensor = (
                grain_shaped * (MICRO_GRAIN_STRENGTH * 0.08) * luma_gate
            )

            # If a facial mask is provided, confine grain strictly within the face boundary
            if color_mask is not None:
                g_mask: torch.Tensor = color_mask.to(
                    device=image_after_postproc_float_0_1.device,
                    dtype=torch.float32,
                    copy=True,
                )
                if g_mask.dim() == 2:
                    g_mask = g_mask.unsqueeze(0)
                if g_mask.shape[-1] != w_proc or g_mask.shape[-2] != h_proc:
                    g_mask = v2.functional.resize(
                        g_mask, [h_proc, w_proc], antialias=True
                    )
                if g_mask.dim() == 3 and g_mask.shape[0] != 1:
                    g_mask = g_mask[0:1]
                grain_delta = grain_delta * g_mask.clamp(0.0, 1.0)

            image_after_postproc_float_0_1 = (
                image_after_postproc_float_0_1 + grain_delta
            ).clamp_(0.0, 1.0)

        final_image_uint8: torch.Tensor = (
            (image_after_postproc_float_0_1 * 255.0).round_().clamp_(0.0, 255.0).byte()
        )

        if h_proc != h_input or w_proc != w_input:
            output_image_cxhxw_uint8: torch.Tensor = v2.functional.resize(
                final_image_uint8,
                [h_input, w_input],
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
        else:
            output_image_cxhxw_uint8 = final_image_uint8

        if kv_tensor_map_for_this_run is not None:
            del kv_tensor_map_for_this_run

        del image_after_postproc_float_0_1
        del final_image_uint8

        return output_image_cxhxw_uint8
