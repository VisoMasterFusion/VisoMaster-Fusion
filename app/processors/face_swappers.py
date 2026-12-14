import os
import torch
import threading
import weakref
from collections import OrderedDict
from torchvision.transforms import v2
from app.processors.utils import faceutil
from app.processors.models_data import models_dir
import numpy as np
from numpy.linalg import norm as l2norm
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker


class FaceSwappers:
    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ) -> None:
        self.models_processor = models_processor
        self.function_worker = function_worker

        # Support dual-swapper pipelines without ping-pong eviction
        self._active_swapper_models: OrderedDict[str, bool] = OrderedDict()
        self._MAX_ACTIVE_SWAPPERS: int = 2

        self.current_arcface_model: str | None = None
        # FS-PERF-02: cache input/output names per InferenceSession.
        #
        # Keyed by the session object itself, not id(session). Sessions are
        # unloaded whenever the swapper or provider changes, and CPython reuses
        # the freed address for the next allocation — so an id() key could hand a
        # newly loaded model the previous model's IO names. That surfaced as
        # "Failed to find input name in the mapping: input.1" when GhostArcFace
        # (input "img") landed on the address of a released Inswapper128ArcFace
        # (input "input.1"). A weak-keyed map drops entries as soon as the
        # session is collected, so a stale name can never be read back.
        self._session_io_name_cache: weakref.WeakKeyDictionary = (
            weakref.WeakKeyDictionary()
        )
        self._io_cache_lock = threading.Lock()
        self.resize_112 = v2.Resize(
            (112, 112), interpolation=v2.InterpolationMode.BILINEAR, antialias=True
        )
        self.swapper_models: list[str] = [
            "Inswapper128",
            "AlphaFace",
            "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C",
            "SimSwap512",
            "GhostFacev1",
            "GhostFacev2",
            "GhostFacev3",
            "CSCS",
        ]
        self.arcface_models: list[str] = [
            "Inswapper128ArcFace",
            "SimSwapArcFace",
            "GhostArcFace",
            "CSCSArcFace",
            "CSCSIDArcFace",
        ]
        # AlphaFace ships its own ArcFace->ID projection matrix; loaded on first use.
        self._alphaface_emap: np.ndarray | None = None

    @property
    def current_swapper_model(self) -> str | None:
        """Backward-compatible property returning the most recently active swapper."""
        with self.models_processor.model_lock:
            if self._active_swapper_models:
                return next(reversed(self._active_swapper_models))
            return None

    @current_swapper_model.setter
    def current_swapper_model(self, value: str | None) -> None:
        with self.models_processor.model_lock:
            if value is not None:
                self._active_swapper_models[value] = True
                self._active_swapper_models.move_to_end(value)

    def unload_models(self) -> None:
        with self.models_processor.model_lock:
            self._active_swapper_models.clear()
            self.current_arcface_model = None
            for model_name in self.swapper_models:
                self.models_processor.unload_model(model_name)
            for model_name in self.arcface_models:
                self.models_processor.unload_model(model_name)

    def _manage_model(self, new_model_name: str) -> None:
        # FS-RACE-01: protect read-modify-write of active swappers with lock
        with self.models_processor.model_lock:
            if new_model_name in self._active_swapper_models:
                self._active_swapper_models.move_to_end(new_model_name)
                return

            # Keep up to 2 active swapper models in VRAM for seamless dual swapping
            while len(self._active_swapper_models) >= self._MAX_ACTIVE_SWAPPERS:
                oldest_model, _ = self._active_swapper_models.popitem(last=False)
                if oldest_model != new_model_name:
                    if oldest_model == "DeepFaceLive (DFM)":
                        for dfm_name in list(
                            getattr(self.models_processor, "dfm_models", {}).keys()
                        ):
                            if not self.models_processor.is_model_active_in_ui(
                                dfm_name
                            ):
                                self.models_processor.unload_dfm_model(dfm_name)
                    else:
                        self.models_processor.unload_model(oldest_model)

    def _load_swapper_model(self, model_name: str) -> Any:
        """Handles loading and swapping of swapper models."""
        self._manage_model(model_name)
        model = self.models_processor.models.get(model_name)
        if not model:
            model = self.models_processor.load_model(model_name)
        # FS-BUG-07 / N-M10: commit state and enforce _MAX_ACTIVE_SWAPPERS atomically
        # after concurrent loads so two threads can't exceed the cap together.
        if model is not None:
            with self.models_processor.model_lock:
                self._active_swapper_models[model_name] = True
                self._active_swapper_models.move_to_end(model_name)
                while len(self._active_swapper_models) > self._MAX_ACTIVE_SWAPPERS:
                    oldest_model, _ = self._active_swapper_models.popitem(last=False)
                    if oldest_model != model_name:
                        if oldest_model == "DeepFaceLive (DFM)":
                            for dfm_name in list(
                                getattr(self.models_processor, "dfm_models", {}).keys()
                            ):
                                if not self.models_processor.is_model_active_in_ui(
                                    dfm_name
                                ):
                                    self.models_processor.unload_dfm_model(dfm_name)
                        else:
                            self.models_processor.unload_model(oldest_model)
        return model

    def _run_model_with_lazy_build_check(
        self, model_name: str, ort_session, io_binding, *, sync_outputs: bool = False
    ):
        """
        Runs the ONNX session with IOBinding, handling TensorRT lazy build dialogs.
        This centralizes the try/finally logic for showing/hiding the build progress dialog
        and includes the critical synchronization step for CUDA or other devices.

        Args:
            model_name (str): The name of the model being run.
            ort_session: The ONNX Runtime session instance.
            io_binding: The pre-configured IOBinding object.
            sync_outputs: If True, synchronize the session's async CUDA stream before
                returning (required whenever the caller immediately invokes
                ``io_binding.copy_outputs_to_cpu()``).
        """
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            if sync_outputs:
                try:
                    self.function_worker.run_ort_with_iobinding(
                        ort_session, io_binding, sync_outputs=True
                    )
                except TypeError:
                    self.function_worker.run_ort_with_iobinding(ort_session, io_binding)
            else:
                self.function_worker.run_ort_with_iobinding(ort_session, io_binding)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    @torch.no_grad()
    def run_recognize_direct(
        self,
        img,
        kps,
        similarity_type="Auto",
        arcface_model="Inswapper128ArcFace",
        skip_align: bool = False,
    ):
        # FS-RACE-01: protect read-modify-write of current_arcface_model with lock
        with self.models_processor.model_lock:
            if (
                self.current_arcface_model
                and self.current_arcface_model != arcface_model
            ):
                prev_arcface = self.current_arcface_model
                self.models_processor.unload_model(prev_arcface)
                if prev_arcface == "CSCSArcFace":
                    self.models_processor.unload_model("CSCSIDArcFace")
            self.current_arcface_model = arcface_model

        ort_session = self.models_processor.models.get(arcface_model)
        if not ort_session:
            ort_session = self.models_processor.load_model(arcface_model)

        if not ort_session:
            print(
                f"[WARN] ArcFace model '{arcface_model}' failed to load. Skipping recognition."
            )
            return None, None

        if arcface_model == "CSCSArcFace":
            embedding, cropped_image = self.recognize_cscs(
                img, kps, ort_session=ort_session
            )
        else:
            embedding, cropped_image = self.recognize(
                arcface_model,
                img,
                kps,
                similarity_type=similarity_type,
                ort_session=ort_session,
                skip_align=skip_align,
            )

        return embedding, cropped_image

    @torch.no_grad()
    def run_recognize(
        self, img, kps, similarity_type="Auto", face_swapper_model="Inswapper128"
    ):
        arcface_model = self.function_worker.get_arcface_model(face_swapper_model)
        return self.run_recognize_direct(img, kps, similarity_type, arcface_model)

    @torch.no_grad()
    def recognize(
        self,
        arcface_model,
        img,
        face_kps,
        similarity_type=None,
        ort_session=None,
        skip_align: bool = False,
    ):
        """
        Generates the face embedding using the specified ArcFace model and alignment strategy.
        Honors explicit 'Opal' / 'Optimal' similarity_type; in 'Auto'/default mode uses
        canonical arcface112 (Opal) normally and switches to 5-template arcfacemap (Optimal)
        only on extreme yaw (> 45 deg, never pitch) to prevent mid-video embedding flips.
        """
        if ort_session is None:
            ort_session = self.models_processor.models.get(arcface_model)
        if not ort_session:
            return None, None

        if skip_align:
            if img.shape[-2:] != (112, 112):
                img = v2.functional.resize(
                    img,
                    [112, 112],
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=True,
                )
        else:
            if similarity_type == "Opal":
                actual_mode = "Opal"
            elif similarity_type == "Optimal":
                actual_mode = "Optimal"
            else:
                yaw, _ = faceutil.calc_face_yaw_pitch(face_kps)
                actual_mode = "Optimal" if abs(yaw) > 45.0 else "Opal"

            # --- ALIGNMENT STRATEGIES (Delegated to faceutil) ---
            if actual_mode == "Optimal":
                # Pose-aware canonical 5-template yaw alignment (arcfacemap) for side profiles
                img, _ = faceutil.warp_face_by_face_landmark_5(
                    img,
                    face_kps,
                    image_size=112,
                    mode="arcfacemap",
                    interpolation=v2.InterpolationMode.BILINEAR,
                )
            else:
                # Standard frontal alignment (arcface112)
                img, _ = faceutil.warp_face_by_face_landmark_5(
                    img,
                    face_kps,
                    image_size=112,
                    mode="arcface112",
                    interpolation=v2.InterpolationMode.BILINEAR,
                )

        # --- NORMALIZATION & PRE-PROCESSING ---
        cropped_image = img.permute(1, 2, 0).clone()  # Store for display/debug (H,W,3)

        was_uint8 = img.dtype == torch.uint8
        if was_uint8:
            img = img.float()

        # CLONE: Prevent race conditions if Kornia passed a reference
        img = img.clone()

        # OPTIMIZED: In-Place math operations (.sub_ and .div_)
        if arcface_model == "Inswapper128ArcFace":
            if not was_uint8 and img.max() <= 1.0:
                img.mul_(255.0)
            img.sub_(127.5).div_(127.5)

        elif arcface_model == "SimSwapArcFace":
            img.div_(255.0)
            v2.functional.normalize(
                img, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), inplace=True
            )
        else:
            img.div_(127.5).sub_(1.0)

        # --- INFERENCE ---
        img = torch.unsqueeze(img, 0).contiguous()

        with self._io_cache_lock:
            if ort_session not in self._session_io_name_cache:
                self._session_io_name_cache[ort_session] = {
                    "input": ort_session.get_inputs()[0].name,
                    "outputs": [o.name for o in ort_session.get_outputs()],
                }
            input_name = self._session_io_name_cache[ort_session]["input"]
            output_names = self._session_io_name_cache[ort_session]["outputs"]

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name=input_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=img.size(),
            buffer_ptr=img.data_ptr(),
        )

        for name in output_names:
            io_binding.bind_output(
                name,
                self.models_processor.device_type,
                self.models_processor.binding_device_id,
            )

        self._run_model_with_lazy_build_check(
            arcface_model, ort_session, io_binding, sync_outputs=True
        )

        return np.array(io_binding.copy_outputs_to_cpu()).flatten(), cropped_image

    @torch.no_grad()
    def preprocess_image_cscs(self, img, face_kps):
        """
        Preprocesses the image for the CSCS ArcFace models.
        OPTIMIZED: Uses torchvision v2 for fast GPU affine transformations.
        BUGFIX: Resolves skimage deprecation warning while keeping exact
        mathematical alignment required by CSCS.
        """
        tform = faceutil.estimate_face_similarity(
            face_kps, self.models_processor.FFHQ_kps
        )
        if tform is None:
            raise faceutil.FaceAlignmentError("Could not align landmarks for CSCS")

        # GPU Accelerated Affine Transformation (img is already a GPU Tensor here)
        # We preserve the exact center=(0,0) geometry required by CSCS models.
        temp = v2.functional.affine(
            img,
            angle=tform.rotation * 57.2958,  # Rad to Deg
            translate=(tform.translation[0], tform.translation[1]),
            scale=tform.scale,
            shear=0.0,
            interpolation=v2.InterpolationMode.BILINEAR,
            center=(0, 0),
        )

        # Fast GPU Crop and Resize
        temp = v2.functional.crop(temp, top=0, left=0, height=512, width=512)
        image = self.resize_112(temp)

        cropped_image = image.permute(1, 2, 0).clone()

        if image.dtype == torch.uint8:
            image = image.float()

        # CLONE: Prevent cross-thread race conditions before in-place math
        image = image.clone()

        # OPTIMIZED: In-place division and normalization for CSCS [-1.0, 1.0] standard
        image.div_(255.0)
        v2.functional.normalize(image, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)

        return torch.unsqueeze(image, 0).contiguous(), cropped_image

    @torch.no_grad()
    def recognize_cscs(self, img, face_kps, ort_session=None):
        img, cropped_image = self.preprocess_image_cscs(img, face_kps)

        model_name = "CSCSArcFace"
        model = (
            ort_session
            if ort_session is not None
            else self.models_processor.models.get(model_name)
        )
        if not model:
            print("[ERROR] CSCSArcFace model not loaded in recognize_cscs.")
            return None, None

        io_binding = model.io_binding()

        # SAFETY: Clear bindings to prevent thread caching errors
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=img.size(),
            buffer_ptr=img.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
        )

        self._run_model_with_lazy_build_check(
            model_name, model, io_binding, sync_outputs=True
        )

        output = io_binding.copy_outputs_to_cpu()[0]

        # Exact p=2 normalization math required by CSCS
        embedding = torch.from_numpy(output).to("cpu")
        embedding = torch.nn.functional.normalize(embedding, dim=-1, p=2)
        embedding = embedding.numpy().flatten()

        embedding_id = self.recognize_cscs_id_adapter(img, None)

        if embedding_id.size == embedding.size:
            embedding = embedding + embedding_id

        return embedding, cropped_image

    @torch.no_grad()
    def recognize_cscs_id_adapter(self, img, face_kps):
        model_name = "CSCSIDArcFace"
        model = self.models_processor.models.get(model_name)
        if not model:
            model = self.models_processor.load_model(model_name)

        if not model:
            print(f"[WARN] {model_name} model not loaded.")
            return np.array([])

        if face_kps is not None:
            img, _ = self.preprocess_image_cscs(img, face_kps)

        io_binding = model.io_binding()

        # SAFETY: Clear bindings
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=img.size(),
            buffer_ptr=img.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
        )

        self._run_model_with_lazy_build_check(
            model_name, model, io_binding, sync_outputs=True
        )

        output = io_binding.copy_outputs_to_cpu()[0]

        # Exact p=2 normalization math required by CSCS
        embedding_id = torch.from_numpy(output).to("cpu")
        embedding_id = torch.nn.functional.normalize(embedding_id, dim=-1, p=2)

        return embedding_id.numpy().flatten()

    def calc_swapper_latent_cscs(self, source_embedding: np.ndarray) -> np.ndarray:
        latent = source_embedding.reshape((1, -1))
        return latent

    @torch.no_grad()
    def run_swapper_cscs(
        self, image: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        model_name = "CSCS"
        model = self._load_swapper_model(model_name)
        if not model:
            print("[ERROR] CSCS model not loaded.")
            output.zero_()
            return

        # SAFETY: Contiguous memory blocks required by TensorRT
        if not image.is_contiguous():
            image = image.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        caller_output = output
        out_buf = output if output.is_contiguous() else output.contiguous()

        io_binding = model.io_binding()

        # SAFETY: Clear bindings
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        # Hardcoded IO names validated by standard CSCS export
        io_binding.bind_input(
            name="input_1",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="input_2",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=out_buf.data_ptr(),
        )

        self._run_model_with_lazy_build_check(model_name, model, io_binding)
        if out_buf is not caller_output:
            caller_output.copy_(out_buf)

    def _calc_emap_latent(self, source_embedding: np.ndarray) -> np.ndarray:
        """FS-PERF-05: shared emap-based latent computation extracted from
        calc_inswapper_latent and calc_swapper_latent_iss."""
        src = np.asarray(source_embedding, dtype=np.float32)
        src_norm = float(l2norm(src))
        emap = self.models_processor.emap
        emap_arr = emap if isinstance(emap, np.ndarray) else np.asarray(emap)
        if not np.isfinite(src_norm) or src_norm <= 1e-12:
            return np.zeros((1, emap_arr.shape[-1]), dtype=np.float32)
        n_e = src / src_norm
        latent = n_e.reshape((1, -1))
        latent = np.dot(latent, emap_arr)
        lat_norm = float(np.linalg.norm(latent))
        if np.isfinite(lat_norm) and lat_norm > 1e-12:
            latent /= lat_norm
        return latent

    def _ensure_emap(self, preferred_model: str | None = None) -> bool:
        """Ensures emap is loaded without pinning an unused Inswapper128 GPU session."""
        if (
            not hasattr(self.models_processor, "emap")
            or not isinstance(self.models_processor.emap, np.ndarray)
            or self.models_processor.emap.size == 0
        ):
            models_path = (
                getattr(self.models_processor, "models_path", {})
                if hasattr(self.models_processor, "models_path")
                else {}
            )
            candidate_names: list[str] = []
            for name in (
                preferred_model,
                "Inswapper128",
                "InStyleSwapper256 Version A",
                "InStyleSwapper256 Version B",
                "InStyleSwapper256 Version C",
            ):
                if name and name not in candidate_names:
                    candidate_names.append(name)

            extracted = False
            for cand_name in candidate_names:
                onnx_path = (
                    models_path.get(cand_name)
                    if isinstance(models_path, dict)
                    else None
                )
                if not onnx_path or not os.path.exists(onnx_path):
                    continue
                try:
                    import onnx
                    from onnx import numpy_helper

                    graph = onnx.load(onnx_path).graph
                    emap_init = None
                    for init in graph.initializer:
                        if init.name == "emap":
                            emap_init = init
                            break
                    if emap_init is None and graph.initializer:
                        last_init = graph.initializer[-1]
                        if tuple(last_init.dims) == (512, 512):
                            emap_init = last_init
                    if emap_init is not None:
                        arr = numpy_helper.to_array(emap_init)
                        if arr.shape == (512, 512):
                            self.models_processor.emap = arr
                            extracted = True
                            break
                except Exception as e:
                    print(
                        f"[WARN] Direct emap extraction from '{cand_name}' failed ({e})."
                    )

            if not extracted:
                was_loaded = bool(
                    getattr(self.models_processor, "models", {}).get("Inswapper128")
                )
                self.models_processor.load_model("Inswapper128")
                if not was_loaded and "Inswapper128" not in self._active_swapper_models:
                    if hasattr(self.models_processor, "unload_model"):
                        self.models_processor.unload_model("Inswapper128")

        return (
            hasattr(self.models_processor, "emap")
            and isinstance(self.models_processor.emap, np.ndarray)
            and self.models_processor.emap.size > 0
        )

    def calc_inswapper_latent(self, source_embedding: np.ndarray) -> np.ndarray | None:
        if not self._ensure_emap():
            print("[ERROR] Emap could not be loaded for latent calculation.")
            # FS-ROBUST-01: return None so callers can detect and handle the failure
            return None

        return self._calc_emap_latent(source_embedding)

    def calc_swapper_latent_alphaface(
        self, source_embedding: np.ndarray
    ) -> np.ndarray | None:
        """Projects the shared W600K ArcFace embedding into AlphaFace ID space.

        AlphaFace does not embed its projection matrix in the ONNX graph the way
        Inswapper does, so the matrix ships as a repo asset instead of being read
        back from the model. Returns ``None`` on any failure so the caller can
        skip the swap instead of feeding the model garbage.
        """
        if self._alphaface_emap is None:
            emap_path = models_dir / "alphaface" / "emp.npy"
            try:
                emap = np.load(emap_path).astype(np.float32)
            except (OSError, ValueError) as exc:
                print(f"[ERROR] Could not load AlphaFace identity projection: {exc}")
                return None
            if emap.shape != (512, 512):
                print(
                    "[ERROR] AlphaFace identity projection must have shape (512, 512)."
                )
                return None
            self._alphaface_emap = emap

        embedding = np.asarray(source_embedding, dtype=np.float32).reshape(1, -1)
        if embedding.shape[1] != 512:
            print("[ERROR] AlphaFace requires a 512-dimensional ArcFace embedding.")
            return None
        latent = np.dot(embedding, self._alphaface_emap)
        latent_norm = np.linalg.norm(latent)
        if not np.isfinite(latent_norm) or latent_norm <= 1e-12:
            print("[ERROR] AlphaFace produced an invalid identity projection.")
            return None
        return latent / latent_norm

    @torch.no_grad()
    def run_swapper_alphaface(
        self, image: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        model_name = "AlphaFace"

        model = self._load_swapper_model(model_name)
        if not model:
            # The caller falls back to the unswapped crop when the buffer stays
            # empty, so zero it rather than leaving uninitialised VRAM.
            output.zero_()
            print(
                "[ERROR] AlphaFace model not loaded. Run 'python download_models.py' "
                "to install model_assets/alphaface/alphaface_swapper_fused_norm.onnx."
            )
            return

        image = image.contiguous()
        embedding = embedding.contiguous()
        caller_output = output
        out_buf = output if output.is_contiguous() else output.contiguous()

        io_binding = model.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()
        io_binding.bind_input(
            name="target",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="source_embedding",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=out_buf.data_ptr(),
        )

        self._run_model_with_lazy_build_check(model_name, model, io_binding)
        if out_buf is not caller_output:
            caller_output.copy_(out_buf)

    @torch.no_grad()
    def run_swapper_alphaface_batched(
        self, images: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        """Batched AlphaFace inference for sub-pixel 512px phase-shift resolution mode.

        Optimized zero-copy tile execution using a persistent IOBinding instance
        and direct GPU pointer offsets across contiguous sub-pixel phase slices.
        """
        model_name: str = "AlphaFace"
        model = self._load_swapper_model(model_name)
        if not model:
            output.zero_()
            print("[ERROR] AlphaFace model not loaded for batched execution.")
            return

        if not images.is_contiguous():
            images = images.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        caller_output = output
        out_buf = output if output.is_contiguous() else output.contiguous()

        batch_size: int = images.shape[0]
        device_type: str = self.models_processor.device_type
        device_id: int = self.models_processor.binding_device_id

        io_binding = model.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        # Bind static source_embedding once outside the tile loop
        io_binding.bind_input(
            name="source_embedding",
            device_type=device_type,
            device_id=device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )

        def _bind_tile(idx: int) -> None:
            img_tile: torch.Tensor = images[idx : idx + 1]
            out_tile: torch.Tensor = out_buf[idx : idx + 1]
            io_binding.bind_input(
                name="target",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 3, 256, 256),
                buffer_ptr=img_tile.data_ptr(),
            )
            io_binding.bind_output(
                name="output",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 3, 256, 256),
                buffer_ptr=out_tile.data_ptr(),
            )

        run_batch = getattr(self.function_worker, "run_ort_with_iobinding_batch", None)
        if callable(run_batch):
            is_lazy_build = self.models_processor.check_and_clear_pending_build(
                model_name
            )
            if is_lazy_build:
                self.models_processor.show_build_dialog.emit(
                    "Finalizing TensorRT Build",
                    f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
                )
            try:
                run_batch(model, io_binding, _bind_tile, batch_size)
            finally:
                if is_lazy_build:
                    self.models_processor.hide_build_dialog.emit()
        else:
            for idx in range(batch_size):
                _bind_tile(idx)
                self._run_model_with_lazy_build_check(model_name, model, io_binding)

        if out_buf is not caller_output:
            caller_output.copy_(out_buf)

    @torch.no_grad()
    def run_inswapper(
        self, image: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        model_name = "Inswapper128"

        # ORT-based inference
        model = self._load_swapper_model(model_name)
        if not model:
            print("[ERROR] Inswapper128 model not loaded.")
            output.zero_()
            return

        # FORCE CONTIGUOUS: Essential safety check.
        # Ensures that the memory pointer passed to TensorRT is valid and linear.
        if not image.is_contiguous():
            image = image.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        caller_output = output
        out_buf = output if output.is_contiguous() else output.contiguous()

        io_binding = model.io_binding()

        # Clear previous bindings to avoid pointer caching issues
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        io_binding.bind_input(
            name="target",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 128, 128),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="source",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 128, 128),
            buffer_ptr=out_buf.data_ptr(),
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, model, io_binding)
        if out_buf is not caller_output:
            caller_output.copy_(out_buf)

    @torch.no_grad()
    def run_inswapper_batched(
        self, images: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        """Batched InSwapper inference for pixel-shift resolution mode.

        Optimized zero-copy tile execution using a persistent IOBinding instance
        and direct GPU pointer offsets into contiguous memory blocks.
        """
        model_name: str = "Inswapper128"
        model = self._load_swapper_model(model_name)
        if not model:
            print("[ERROR] Inswapper128 model not loaded.")
            output.zero_()
            return

        # Ensure memory contiguity once outside the tile loop
        if not images.is_contiguous():
            images = images.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        caller_output = output
        out_buf = output if output.is_contiguous() else output.contiguous()

        batch_size: int = images.shape[0]
        device_type: str = self.models_processor.device_type
        device_id: int = self.models_processor.binding_device_id

        # Reuse a single IOBinding instance across tiles; bind static source once
        io_binding = model.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()
        io_binding.bind_input(
            name="source",
            device_type=device_type,
            device_id=device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )

        def _bind_tile(idx: int) -> None:
            img_tile: torch.Tensor = images[idx : idx + 1]
            out_tile: torch.Tensor = out_buf[idx : idx + 1]
            io_binding.bind_input(
                name="target",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 3, 128, 128),
                buffer_ptr=img_tile.data_ptr(),
            )
            io_binding.bind_output(
                name="output",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 3, 128, 128),
                buffer_ptr=out_tile.data_ptr(),
            )

        run_batch = getattr(self.function_worker, "run_ort_with_iobinding_batch", None)
        if callable(run_batch):
            is_lazy_build = self.models_processor.check_and_clear_pending_build(
                model_name
            )
            if is_lazy_build:
                self.models_processor.show_build_dialog.emit(
                    "Finalizing TensorRT Build",
                    f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
                )
            try:
                run_batch(model, io_binding, _bind_tile, batch_size)
            finally:
                if is_lazy_build:
                    self.models_processor.hide_build_dialog.emit()
        else:
            for idx in range(batch_size):
                _bind_tile(idx)
                self._run_model_with_lazy_build_check(model_name, model, io_binding)

        if out_buf is not caller_output:
            caller_output.copy_(out_buf)

    def calc_swapper_latent_ghost(self, source_embedding: np.ndarray) -> np.ndarray:
        latent = source_embedding.reshape((1, -1))

        return latent

    def calc_swapper_latent_iss(
        self, source_embedding: np.ndarray, version: str = "A"
    ) -> np.ndarray | None:
        # FS-PERF-05: reuse shared _ensure_emap / _calc_emap_latent helpers
        preferred = f"InStyleSwapper256 Version {version}"
        try:
            has_emap = self._ensure_emap(preferred_model=preferred)
        except TypeError:
            has_emap = self._ensure_emap()
        if not has_emap:
            print(
                "[ERROR] Emap could not be loaded for InStyleSwapper256 "
                "(requires Inswapper128 weights or an embedded 512x512 emap). Skipping swap."
            )
            return None

        return self._calc_emap_latent(source_embedding)

    @torch.no_grad()
    def run_iss_swapper(
        self,
        image: torch.Tensor,
        embedding: torch.Tensor,
        output: torch.Tensor,
        version: str = "A",
    ) -> None:
        model_name = f"InStyleSwapper256 Version {version}"
        model = self._load_swapper_model(model_name)
        if not model:
            print(f"[ERROR] {model_name} model not loaded.")
            output.zero_()
            return

        if not image.is_contiguous():
            image = image.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        caller_output = output
        out_buf = output if output.is_contiguous() else output.contiguous()

        io_binding = model.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()
        io_binding.bind_input(
            name="target",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="source",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=out_buf.data_ptr(),
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, model, io_binding)
        if out_buf is not caller_output:
            caller_output.copy_(out_buf)

    def calc_swapper_latent_simswap512(
        self, source_embedding: np.ndarray
    ) -> np.ndarray:
        latent = np.asarray(source_embedding, dtype=np.float32).reshape(1, -1)
        lat_norm = np.linalg.norm(latent, axis=1, keepdims=True)
        valid = np.isfinite(lat_norm) & (lat_norm > 1e-12)
        safe_norm = np.where(valid, lat_norm, np.float32(1.0))
        return np.where(valid, latent / safe_norm, np.float32(0.0)).astype(
            np.float32, copy=False
        )

    @torch.no_grad()
    def run_swapper_simswap512(
        self, image: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        model_name = "SimSwap512"
        model = self._load_swapper_model(model_name)
        if not model:
            print("[ERROR] SimSwap512 model not loaded.")
            output.zero_()
            return

        if not image.is_contiguous():
            image = image.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        caller_output = output
        out_buf = output if output.is_contiguous() else output.contiguous()

        io_binding = model.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()
        io_binding.bind_input(
            name="input",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="onnx::Gemm_1",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 512, 512),
            buffer_ptr=out_buf.data_ptr(),
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, model, io_binding)
        if out_buf is not caller_output:
            caller_output.copy_(out_buf)

    @torch.no_grad()
    def run_swapper_ghostface(
        self,
        image: torch.Tensor,
        embedding: torch.Tensor,
        output: torch.Tensor,
        swapper_model: str = "GhostFace-v2",
    ) -> None:
        model_name = None
        if swapper_model == "GhostFace-v1":
            model_name = "GhostFacev1"
        elif swapper_model == "GhostFace-v2":
            model_name = "GhostFacev2"
        elif swapper_model == "GhostFace-v3":
            model_name = "GhostFacev3"

        if not model_name:
            print(f"[ERROR] Unknown GhostFace model version: {swapper_model}")
            output.zero_()
            return

        ghostfaceswap_model = self._load_swapper_model(model_name)
        if not ghostfaceswap_model:
            print(f"[ERROR] {model_name} model not loaded.")
            output.zero_()
            return

        if not image.is_contiguous():
            image = image.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        caller_output = output
        out_buf = output if output.is_contiguous() else output.contiguous()

        # FS-ROBUST-02: introspect output name dynamically instead of hardcoding node IDs
        with self._io_cache_lock:
            if ghostfaceswap_model not in self._session_io_name_cache:
                self._session_io_name_cache[ghostfaceswap_model] = {
                    "input": ghostfaceswap_model.get_inputs()[0].name,
                    "outputs": [o.name for o in ghostfaceswap_model.get_outputs()],
                }
            output_name = self._session_io_name_cache[ghostfaceswap_model]["outputs"][0]

        io_binding = ghostfaceswap_model.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()
        io_binding.bind_input(
            name="target",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="source",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )
        io_binding.bind_output(
            name=output_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=out_buf.data_ptr(),
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(
            model_name, ghostfaceswap_model, io_binding
        )
        if out_buf is not caller_output:
            caller_output.copy_(out_buf)
