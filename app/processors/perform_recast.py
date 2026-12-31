"""PerformRecast — expression-only "Recast" backend for the Face Expression Restorer.

PerformRecast (CVPR 2026) transfers the *expression* of a driving face onto a
source face while preserving the source's identity and head pose. Inside
VisoMaster the driving face is the original pre-swap face and the source is the
swapped face, mirroring the role of the LivePortrait-based expression restorer.

It uses four exported ONNX sub-networks (see ``models_data.py``):

    F  PerformRecastAppearanceFeatureExtractor  (B,3,512,512)[0,1] -> feature_3d (B,32,16,64,64)
    M  PerformRecastMotionExtractor             (B,3,256,256)[0,1] -> pitch,yaw,roll,t,exp,scale,kp
    W  PerformRecastWarpingModule               feature_3d,kp_driving,kp_source -> occlusion_map,deformation,out (B,256,64,64)
    G  PerformRecastSpadeGenerator              feature (B,256,64,64) -> out (B,3,512,512)[0,1]

The model uses 49 implicit keypoints (NUM_KP = 49) — not LivePortrait's 21 — and
a head-pose binning convention of ``softmax * 3 - 99`` (HopeNet), which differs
from LivePortrait's ``- 97.5``. The keypoint transform and the two composition
modes are ported verbatim from the reference ``src/pipeline.py`` /
``scripts/onnx_inference.py`` so behaviour matches the upstream model.

All graph I/O is float32 regardless of internal precision (FP16 / FP32 on
TensorRT and TensorRT-RTX via ``trt_rtx_repairs``).
"""

from typing import TYPE_CHECKING, Any
import threading

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker

# Implicit keypoint count of the PerformRecast motion model
# (performrecast_models.yaml -> common_params.num_kp).
NUM_KP = 49

# ONNX model registry keys for the four sub-networks.
APPEARANCE_MODEL = "PerformRecastAppearanceFeatureExtractor"
MOTION_MODEL = "PerformRecastMotionExtractor"
WARPING_MODEL = "PerformRecastWarpingModule"
SPADE_MODEL = "PerformRecastSpadeGenerator"

# Mapping of the user-facing mode label -> upstream inference_mode integer.
MODE_REPLACEMENT = "Replacement"  # inference_mode 1
MODE_ENHANCEMENT = "Enhancement"  # inference_mode 2
MODE_ADVANCED = "Advanced"  # Relative mode


class PerformRecast:
    """onnxruntime-backed runner for the four PerformRecast sub-networks.

    Mirrors the structure of :class:`app.processors.face_editors.FaceEditors`:
    models are lazily loaded through ``models_processor.load_model`` on first
    use and can be released together via :meth:`unload_models`.
    """

    # All four ONNX models, grouped so the UI can load/unload them together.
    model_group = [APPEARANCE_MODEL, MOTION_MODEL, WARPING_MODEL, SPADE_MODEL]

    # Thread-safe cache lock to prevent race conditions during multi-threaded Tensor allocation
    _cache_lock = threading.Lock()

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ) -> None:
        self.models_processor = models_processor
        self.function_worker = function_worker

    # ------------------------------------------------------------------ #
    # Low-level ONNX runner
    # ------------------------------------------------------------------ #
    def _session(self, model_name: str):
        """Return a loaded InferenceSession for ``model_name`` (lazy load)."""
        session = self.models_processor.models.get(model_name)
        if session is None:
            session = self.models_processor.load_model(model_name)
            if session is not None and model_name not in self.models_processor.models:
                lock = getattr(self.models_processor, "model_lock", None)
                if lock is not None:
                    with lock:
                        if model_name not in self.models_processor.models:
                            self.models_processor.models[model_name] = session
                else:
                    self.models_processor.models[model_name] = session
        if session is None:
            raise RuntimeError(f"Model {model_name} could not be loaded")
        return session

    def _infer(
        self,
        model_name: str,
        inputs: dict[str, torch.Tensor],
        output_specs: dict[str, tuple[int, ...]],
    ) -> dict[str, torch.Tensor]:
        """Run a model and return the requested outputs as torch tensors.

        On CUDA this uses zero-copy onnxruntime IO binding (matching
        ``FaceEditors._run_onnx_io_binding``) so the per-frame inputs/outputs
        stay on the GPU instead of round-tripping through host numpy buffers —
        the original ``session.run(None, feeds)`` path forced a full CPU<->GPU
        copy of every tensor each call (notably the 32x16x64x64 feature volume
        and the 256x64x64 warp output), which is why Recast was slower than the
        IO-bound LivePortrait expression restorer. On CPU (and under the mocked
        sessions used by the unit tests) it falls back to ``session.run``.

        Args:
            model_name: registry key of the sub-network.
            inputs: feed name -> torch tensor (any device/dtype; coerced to
                contiguous float32 on the models_processor device).
            output_specs: output name -> concrete shape for the outputs we
                actually consume. Other graph outputs are still produced but
                left for onnxruntime to allocate (we never read them).

        TensorRT "lazy build" models compile their engine on the first real
        inference (not during the isolated probe). We surface the build dialog
        around that first run so the UI does not appear frozen.
        """
        session = self._session(model_name)
        mp = self.models_processor

        is_lazy_build = False
        check_pending = getattr(mp, "check_and_clear_pending_build", None)
        if callable(check_pending):
            is_lazy_build = check_pending(model_name)
        if is_lazy_build:
            mp.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\n"
                f"This may take several minutes.",
            )
        try:
            if getattr(mp, "device_type", "cpu") == "cuda":
                return self._infer_iobinding(session, inputs, output_specs)
            return self._infer_numpy(session, inputs, output_specs)
        finally:
            if is_lazy_build:
                mp.hide_build_dialog.emit()

    def _infer_iobinding(
        self,
        session: Any,
        inputs: dict[str, torch.Tensor],
        output_specs: dict[str, tuple[int, ...]],
    ) -> dict[str, torch.Tensor]:
        """Zero-copy CUDA inference path (see :meth:`_infer`)."""
        mp = self.models_processor
        io_binding = session.io_binding()

        # Keep references to the coerced input tensors alive until run() — the
        # binding only stores raw data pointers.
        kept = []
        for name, tensor in inputs.items():
            t = tensor.detach().to(mp.device, dtype=torch.float32).contiguous()
            kept.append(t)
            io_binding.bind_input(
                name=name,
                device_type=mp.device_type,
                device_id=mp.binding_device_id,
                element_type=np.float32,
                shape=tuple(t.shape),
                buffer_ptr=t.data_ptr(),
            )

        # Bind Outputs (Strictly requested only)
        # We loop over output_specs directly. We do NOT bind unread outputs.
        # This prevents ONNX Runtime from allocating hidden VRAM blocks and forces
        # all memory management through PyTorch's optimized Caching Allocator.
        out_buffers: dict[str, torch.Tensor] = {}
        for name, shape in output_specs.items():
            buf = torch.empty(shape, dtype=torch.float32, device=mp.device).contiguous()
            out_buffers[name] = buf
            io_binding.bind_output(
                name=name,
                device_type=mp.device_type,
                device_id=mp.binding_device_id,
                element_type=np.float32,
                shape=tuple(buf.shape),
                buffer_ptr=buf.data_ptr(),
            )

        self.function_worker.run_ort_with_iobinding(session, io_binding)

        return out_buffers

    def _infer_numpy(
        self,
        session: Any,
        inputs: dict[str, torch.Tensor],
        output_specs: dict[str, tuple[int, ...]],
    ) -> dict[str, torch.Tensor]:
        """Host (CPU / mocked-session) fallback path (see :meth:`_infer`)."""
        device = self.models_processor.device
        feeds = {}
        for name, tensor in inputs.items():
            if isinstance(tensor, torch.Tensor):
                arr = tensor.detach().cpu().numpy()
            else:
                arr = tensor
            feeds[name] = np.ascontiguousarray(arr, dtype=np.float32)

        names = [o.name for o in session.get_outputs()]
        outs = dict(zip(names, session.run(None, feeds)))
        return {
            name: torch.from_numpy(np.asarray(outs[name])).to(device)
            for name in output_specs
        }

    def prewarm(self) -> None:
        """Load all four sub-networks up front (no inference).

        Loading each model triggers its TensorRT engine build / cache probe (and
        the associated "Building TensorRT Cache" dialog) inside
        ``models_processor.load_model``. Doing this once, eagerly and in a fixed
        order at the start of a Recast frame — instead of lazily interleaved with
        inference — guarantees the build dialog is shown for *every* PerformRecast
        model so the user knows what the app is doing during the (multi-minute)
        engine builds. It is a cheap dict lookup once the models are loaded.
        """
        for model_name in self.model_group:
            self._session(model_name)

    def unload_models(self) -> None:
        """Release all four PerformRecast models and static VRAM caches."""
        for model_name in self.model_group:
            self.models_processor.unload_model(model_name)
        self.clear_caches()

    @classmethod
    def clear_caches(cls) -> None:
        """Clears cached device tensors held by PerformRecast."""
        with cls._cache_lock:
            cls._headpose_idx_cache.clear()
            cls._region_basis_cache.clear()

    # ------------------------------------------------------------------ #
    # Model-level API (mirrors scripts/onnx_inference.py)
    # ------------------------------------------------------------------ #
    @staticmethod
    @torch.no_grad()
    def _to_input(img: torch.Tensor) -> np.ndarray:
        """(C,H,W) uint8/float [0,255] -> (1,3,H,W) float32 [0,1] numpy."""
        # OPTIMIZED: Force a copy to safely detach from the source tensor,
        # then apply hardware-level in-place math to avoid intermediate allocations.
        x = img.detach().to(torch.float32, copy=True)
        x.mul_(1.0 / 255.0).clamp_(0.0, 1.0)

        if x.dim() == 3:
            x = x.unsqueeze(0)

        # Pinned transfer to host memory
        return x.contiguous().cpu().numpy()

    @torch.no_grad()
    def _to_input_t(self, img: torch.Tensor) -> torch.Tensor:
        """(C,H,W) uint8/float [0,255] -> (1,3,H,W) float32 [0,1] on device."""
        # OPTIMIZED: Force a copy so in-place normalization never mutates the caller's float32 tensor.
        x = img.to(
            self.models_processor.device,
            dtype=torch.float32,
            copy=True,
            non_blocking=True,
        )
        x.mul_(1.0 / 255.0).clamp_(0.0, 1.0)

        if x.dim() == 3:
            x = x.unsqueeze(0)
        return x.contiguous()

    @torch.no_grad()
    def extract_appearance(self, img512: torch.Tensor) -> torch.Tensor:
        """F: source crop (C,512,512)[0,255] -> feature_3d (1,32,16,64,64)."""
        out = self._infer(
            APPEARANCE_MODEL,
            {"source_image": self._to_input_t(img512)},
            {"feature_3d": (1, 32, 16, 64, 64)},
        )
        return out["feature_3d"]

    @torch.no_grad()
    def motion(self, img256: torch.Tensor) -> dict[str, torch.Tensor]:
        """M: crop (C,256,256)[0,255] -> raw motion dict as torch tensors.

        Keys: pitch, yaw, roll (1,66); t (1,3); scale (1,3);
        exp, kp reshaped to (1, NUM_KP, 3).
        """
        kp_info = self._infer(
            MOTION_MODEL,
            {"image": self._to_input_t(img256)},
            {
                "pitch": (1, 66),
                "yaw": (1, 66),
                "roll": (1, 66),
                "t": (1, 3),
                "exp": (1, NUM_KP * 3),
                "scale": (1, 3),
                "kp": (1, NUM_KP * 3),
            },
        )
        kp_info["exp"] = kp_info["exp"].reshape(1, -1, 3)
        kp_info["kp"] = kp_info["kp"].reshape(1, -1, 3)
        return kp_info

    @torch.no_grad()
    def warp_decode(
        self, feature_3d, kp_source: torch.Tensor, kp_driving: torch.Tensor
    ) -> torch.Tensor:
        """W + G: D(W(f_s; x_s, x_d)) -> RGB image (1,3,512,512) torch [0,1].

        ``feature_3d`` may be a torch tensor (IO-binding path) or a numpy array
        (legacy/fallback). Note the upstream input ordering: the warping module
        receives ``kp_driving`` first and ``kp_source`` second. The intermediate
        warp feature stays on the GPU between W and G on the CUDA path.
        """
        device = self.models_processor.device
        if not isinstance(feature_3d, torch.Tensor):
            feature_3d = torch.from_numpy(np.asarray(feature_3d)).to(device)
        warped = self._infer(
            WARPING_MODEL,
            {
                "feature_3d": feature_3d,
                "kp_driving": kp_driving,
                "kp_source": kp_source,
            },
            {"out": (1, 256, 64, 64)},
        )["out"]
        out = self._infer(SPADE_MODEL, {"feature": warped}, {"out": (1, 3, 512, 512)})
        return out["out"]

    # ------------------------------------------------------------------ #
    # Geometry — ported verbatim from src/pipeline.py (HopeNet -99 binning)
    # ------------------------------------------------------------------ #

    # Static cache to prevent allocating arange(66) three times per frame
    _headpose_idx_cache: dict[torch.device, torch.Tensor] = {}

    @classmethod
    @torch.no_grad()
    def _headpose_to_degree(cls, pred: torch.Tensor) -> torch.Tensor:
        """(bs,66) pose logits -> (bs,) degrees. PerformRecast uses *3 - 99."""
        device = pred.device

        # Thread-safe dictionary access (capture reference under lock to avoid KeyError on clear_caches)
        with cls._cache_lock:
            idx = cls._headpose_idx_cache.get(device)
            if idx is None:
                idx = torch.arange(66, dtype=torch.float32, device=device)
                cls._headpose_idx_cache[device] = idx

        pred = F.softmax(pred, dim=1)
        return torch.sum(pred * idx, dim=1) * 3 - 99

    @staticmethod
    @torch.no_grad()
    def _rotation_matrix(
        yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor
    ) -> torch.Tensor:
        """(bs,) degree angles -> (bs,3,3) rotation matrix (pitch·yaw·roll)."""
        deg2rad = 3.14 / 180  # match upstream's literal 3.14 constant exactly
        yaw = (yaw * deg2rad).unsqueeze(1)
        pitch = (pitch * deg2rad).unsqueeze(1)
        roll = (roll * deg2rad).unsqueeze(1)

        zeros = torch.zeros_like(pitch)
        ones = torch.ones_like(pitch)

        pitch_mat = torch.cat(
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
        ).view(-1, 3, 3)
        yaw_mat = torch.cat(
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
        ).view(-1, 3, 3)
        roll_mat = torch.cat(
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
        ).view(-1, 3, 3)

        return torch.einsum("bij,bjk,bkm->bim", pitch_mat, yaw_mat, roll_mat)

    @torch.no_grad()
    def build_source_info(
        self, kp_info: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Compute the per-frame source descriptor used during animation.

        Returns a dict with the canonical keypoints ``kp`` (1,N,3), expression
        ``exp`` (1,N,3), rotation ``R`` (1,3,3), ``scale`` (1,3), translation
        ``t`` (1,3, tz zeroed) and the transformed source keypoints ``x_s``.
        """
        kp = kp_info["kp"]
        exp = kp_info["exp"]
        yaw = self._headpose_to_degree(kp_info["yaw"])
        pitch = self._headpose_to_degree(kp_info["pitch"])
        roll = self._headpose_to_degree(kp_info["roll"])
        R = self._rotation_matrix(yaw, pitch, roll)
        scale = kp_info["scale"]
        t = kp_info["t"].clone()
        t[..., 2] = 0  # zero tz

        kp_e = kp + exp
        # OPTIMIZED: Direct Matmul is faster than Einsum string parsing
        kp_rotated = kp_e @ R.transpose(1, 2)
        kp_rotated = kp_rotated * scale.unsqueeze(1)
        x_s = kp_rotated + t.unsqueeze(1)

        return {"kp": kp, "exp": exp, "R": R, "scale": scale, "t": t, "x_s": x_s}

    # ------------------------------------------------------------------ #
    # Expression composition — ported from src/pipeline.py animate loop
    # ------------------------------------------------------------------ #
    # Implicit-keypoint channel groups
    CHEEKS_INDICES = [31, 32, 33, 36, 37, 38]
    JAW_INDICES = [44, 45, 46]
    MOUTH_INDICES = [0, 1, 2, 3, 4, 5, 6, 7]
    EYE_INDICES = [27, 28, 29, 30, 34, 35, 47, 48]
    BROWS_INDICES = [15, 16, 17, 18, 19, 21, 22, 23, 24, 25]

    # OPTIMIZED & SAFE: Use set subtraction to bypass class-scope comprehension quirks
    PURE_STRUCT_INDICES = list(
        set(range(49))
        - set(
            MOUTH_INDICES + EYE_INDICES + CHEEKS_INDICES + JAW_INDICES + BROWS_INDICES
        )
    )

    # Static per-(device, dtype) basis masks of shape (6, 49, 1) for Advanced mode
    # so per-frame weighting uses one fused matmul/sum instead of 6 H2D index scatters.
    _region_basis_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    @classmethod
    @torch.no_grad()
    def _get_region_basis(
        cls, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (device, dtype)
        with cls._cache_lock:
            basis = cls._region_basis_cache.get(key)
            if basis is None:
                cpu_basis = torch.zeros((6, NUM_KP), dtype=torch.float32)
                for row, indices in enumerate(
                    (
                        cls.PURE_STRUCT_INDICES,
                        cls.MOUTH_INDICES,
                        cls.EYE_INDICES,
                        cls.BROWS_INDICES,
                        cls.CHEEKS_INDICES,
                        cls.JAW_INDICES,
                    )
                ):
                    cpu_basis[row, indices] = 1.0
                basis = cpu_basis.to(device=device, dtype=dtype).contiguous()
                cls._region_basis_cache[key] = basis
            return basis

    @torch.no_grad()
    def compose_driven_keypoints(
        self,
        source_info: dict[str, torch.Tensor],
        exp_d: torch.Tensor,
        mode: str = "Replacement",
        factor: float = 1.0,
        region: str = "all",
        eye_driving_weight: float = 1.0,
        lip_driving_weight: float = 1.0,
        brows_driving_weight: float = 1.0,
        cheeks_driving_weight: float = 0.20,
        jaw_driving_weight: float = 0.15,
        structural_blend: float = 0.0,
    ) -> torch.Tensor:
        """Build the driven keypoints ``x_d_i`` fed to the warping module.
        Args:
            source_info: output of :meth:`build_source_info` (the swapped face).
            exp_d: driving expression (1,N,3) from the original face's motion.
            mode: ``"Replacement"`` or ``"Enhancement"`` or ``"Advanced"``.
            factor: expression strength. 0 keeps the source expression, 1 applies
                the full transfer; values >1 exaggerate it.
            region: ``"all"`` | ``"eyes"`` | ``"lips"`` — restrict where the
                driving expression is applied (source expression kept elsewhere).
            eye_driving_weight: in Advanced mode, how strongly the driver
                overrides the source eye-channel identity (0 keeps source eyes,
                1 fully follows the driver).
            lip_driving_weight: in Advanced mode, how strongly the driver
                overrides the source lip channels.
            brows_driving_weight: in Advanced mode, brow driving weight.
            cheeks_driving_weight: in Advanced mode, cheek driving weight.
            jaw_driving_weight: in Advanced mode, jaw driving weight.
            structural_blend: in Advanced mode, relative structural blend weight.
        Mode semantics:
          * Replacement — upstream PerformRecast mode: ``factor=1`` yields the
            driver's expression with fixed upstream cheek (0.7) and jaw (0.8)
            blending weights and source-preserved jaw X/Z and cheek Z channels;
            ``factor`` interpolates source -> that target.
          * Advanced — per-region configurable driving weights using the
            ``eye/lip/brows/cheeks/jaw_driving_weight`` and ``structural_blend``
            arguments.
          * Enhancement — adds the driver's expression on top of the swapped
            face's own expression (``exp_s + factor*exp_d``); ``factor=0`` keeps
            the source, higher values stack/boost the driver's expression.
        The upstream video pipeline uses the driving video's first frame as a
        neutral reference; VisoMaster is stateless per frame, so Enhancement
        treats the implicit keypoint ``exp_d`` (already a delta from the
        canonical keypoints) as the additive delta directly.
        """
        x_s_c = source_info["kp"]
        exp_s = source_info["exp"]
        R = source_info["R"]
        scale = source_info["scale"]
        t = source_info["t"]

        if mode == "Replacement":
            # Original Authors' logic
            cheeks_weight = 0.7
            jaw_weight = 0.8
            modulated = exp_d.clone()

            modulated[:, self.CHEEKS_INDICES, 2] = exp_s[:, self.CHEEKS_INDICES, 2]
            modulated[:, self.JAW_INDICES, 2] = exp_s[:, self.JAW_INDICES, 2]
            modulated[:, self.JAW_INDICES, 0] = exp_s[:, self.JAW_INDICES, 0]

            modulated[:, self.JAW_INDICES, 1] = torch.lerp(
                exp_s[:, self.JAW_INDICES, 1], exp_d[:, self.JAW_INDICES, 1], jaw_weight
            )
            modulated[:, self.CHEEKS_INDICES, :2] = torch.lerp(
                exp_s[:, self.CHEEKS_INDICES, :2],
                exp_d[:, self.CHEEKS_INDICES, :2],
                cheeks_weight,
            )

            new_exp = torch.lerp(exp_s, modulated, factor)

        elif mode == "Advanced":
            # --- 1. GLOBAL ANCHORING ---
            s_struct_center = exp_s[:, self.PURE_STRUCT_INDICES, :].mean(
                dim=1, keepdim=True
            )
            d_struct_center = exp_d[:, self.PURE_STRUCT_INDICES, :].mean(
                dim=1, keepdim=True
            )
            global_offset = s_struct_center - d_struct_center

            aligned_exp_d = exp_d + global_offset
            global_delta = aligned_exp_d - exp_s

            # --- 2. VECTORIZED WEIGHT MAP ---
            # Combine pre-cached (6, 49) basis masks with the 6 UI scalars in one
            # fused multiply-sum instead of 6 per-frame H2D index scatters.
            basis = self._get_region_basis(exp_s.device, exp_s.dtype)
            multipliers = torch.tensor(
                [
                    float(structural_blend) * factor,
                    float(lip_driving_weight) * factor,
                    float(eye_driving_weight) * factor,
                    float(brows_driving_weight) * factor,
                    float(cheeks_driving_weight) * factor,
                    float(jaw_driving_weight) * factor,
                ],
                dtype=exp_s.dtype,
                device=exp_s.device,
            )
            weights = (multipliers @ basis).view(1, NUM_KP, 1)

            # Expand weights to 3D [1, 49, 3].
            # X and Y receive the UI weights. Z (Depth) receives exactly 0.0 to safely lock to source.
            weights_3d = torch.cat(
                [weights, weights, torch.zeros_like(weights)], dim=-1
            )

            # --- 3. FUSED MATH ---
            # A single Multiply-Add operation replaces the entire 13-line slice block and clone()
            new_exp = exp_s + (global_delta * weights_3d)

        elif mode == MODE_ENHANCEMENT:
            # ENHANCEMENT = keep the swapped face's own expression and ADD the
            # driving expression on top of it (scaled by `factor`). This is
            # genuinely additive, so it stays distinct from Replacement (which
            # *replaces* the expression with the driver's). The implicit keypoint
            # `exp` is already a delta from the canonical keypoints, so the
            # driver's `exp_d` acts as the additive expression delta directly —
            # no explicit neutral-reference frame is needed.
            #
            # (Previously this used `exp_s + factor*(exp_d - exp_s)`, i.e. the
            # source's own expression as the neutral reference. At factor=1 that
            # cancels `exp_s` and collapses to `exp_d` — making Enhancement
            # nearly identical to Replacement, which is why switching modes
            # appeared to do nothing.)
            new_exp = exp_s + factor * exp_d
        else:
            raise ValueError(f"Unsupported recast mode: {mode!r}")

        # Optional region gating: keep the source expression outside the region.
        if region != "all":
            indices = self.EYE_INDICES if region == "eyes" else self.MOUTH_INDICES
            gated = exp_s.clone()
            gated[:, indices, :] = new_exp[:, indices, :]
            new_exp = gated

        kp_e = x_s_c + new_exp

        # OPTIMIZED: Direct Matmul is faster than Einsum string parsing.
        # R.mT safely performs batched matrix transpose on the last two dimensions.
        kp_rotated = kp_e @ R.mT
        kp_rotated = kp_rotated * scale.unsqueeze(1)
        x_d_i = kp_rotated + t.unsqueeze(1)

        return x_d_i
