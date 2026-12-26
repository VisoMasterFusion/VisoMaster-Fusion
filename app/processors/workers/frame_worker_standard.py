from collections.abc import Mapping
import math
import threading
import time
from typing import TYPE_CHECKING, Any, Optional, cast

import cv2
import numpy as np
import torch
from torchvision.transforms import v2

from app.processors.models_data import landmark_point_counts
from app.processors.utils import faceutil
from app.helpers.miscellaneous import (
    ParametersDict,
    build_target_face_display_names,
    draw_bounding_boxes_on_detected_faces,
    draw_head_yaw_ring_on_faces,
    paint_landmarks_on_image,
    is_detected_face_eligible_for_matching,
    keypoints_adjustments,
    resolve_detector_input_size,
)
from .frame_worker_pipeline import ensure_target_face_kv_map

if TYPE_CHECKING:
    # Forward reference to the main FrameWorker orchestrator
    from .frame_worker import FrameWorker


def _extract_first_source_kps(target_face: Any, params: Any) -> Optional[np.ndarray]:
    """Safely fetches source kps_5 without TOCTOU dict-key indexing races."""
    if target_face is None or not params.get("FaceKeypointsReplaceEnableToggle", False):
        return None
    assigned_inputs = getattr(target_face, "assigned_input_faces", None)
    if isinstance(assigned_inputs, Mapping):
        store = next(iter(assigned_inputs.values()), None)
        if isinstance(store, Mapping):
            return store.get("kps_5")
    assigned_embeds = getattr(target_face, "assigned_merged_embeddings", None)
    if isinstance(assigned_embeds, Mapping):
        store = next(iter(assigned_embeds.values()), None)
        if isinstance(store, Mapping):
            return store.get("kps_5")
    return None


class StandardProcessor:
    """
    Handles all standard (flat) video and image processing operations.
    Delegates back to the main FrameWorker for pipeline execution (swap_core),
    matching, and shared VRAM caches to guarantee thread safety.
    """

    def __init__(self, worker: "FrameWorker"):
        self.worker = worker

    @torch.no_grad()
    def _handle_swap_core_exception(self, exc: Exception, context_label: str) -> None:
        """Log swap_core failures and trigger VRAM recovery + UI notice on CUDA OOM (Issue #387)."""
        print(f"[ERROR] Standard mode swap_core failed for {context_label}: {exc}")
        err_text = str(exc).lower()
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or any(
            token in err_text
            for token in (
                "out of memory",
                "cudamalloc",
                "failed to allocate memory",
                "bfc_arena",
            )
        )
        if not is_oom:
            return
        try:
            fw = getattr(self.worker, "function_worker", None)
            if fw is not None and hasattr(fw, "request_ort_arena_shrink"):
                fw.request_ort_arena_shrink()
            if fw is not None and callable(getattr(fw, "safe_empty_cuda_cache", None)):
                fw.safe_empty_cuda_cache()
            elif torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            pass
        mw = getattr(self.worker, "main_window", None)
        now = time.monotonic()
        last_warn = getattr(mw, "_last_cuda_oom_toast_ts", 0.0) if mw else 0.0
        if mw is not None and (now - last_warn) >= 10.0:
            mw._last_cuda_oom_toast_ts = now
            toast_sig = getattr(mw, "display_toast_signal", None)
            if toast_sig is not None and hasattr(toast_sig, "emit"):
                try:
                    toast_sig.emit(
                        "CUDA Out of Memory",
                        "VRAM exhausted while swapping a face (showing original face). "
                        "Reclaimed cache; consider lowering threads or enabling TRT memory sharing.",
                        "warning",
                    )
                except Exception:
                    pass

    @torch.no_grad()
    def process_standard_frame(
        self,
        processed_tensor_rgb_uint8: torch.Tensor,
        control: dict,
        stop_event: threading.Event,
    ) -> torch.Tensor:
        """
        Handles the standard (flat) processing logic:
        - Rotation
        - Detection
        - Swapping/Editing
        - Overlays (BBox, Landmarks, Comparison)
        """
        # FW-RACE-02 / M-03: read button state from snapshotted feeder dict,
        # falling back to Qt widgets only when absent.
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

        # FW-RACE-01 / M-03: snapshot target_faces under shared video_processor.state_lock
        # so worker threads never iterate the live dict while the UI thread modifies it.
        vp = getattr(self.worker, "video_processor", None)
        state_lock = getattr(vp, "state_lock", None) or self.worker.lock
        with state_lock:
            target_faces_snapshot = dict(self.worker.main_window.target_faces)

        det_faces_data_for_display = []

        img = processed_tensor_rgb_uint8
        # FW-QUAL-11: rename img_x/img_y to img_w/img_h for clarity
        img_w, img_h = img.size(2), img.size(1)
        scale_applied = False

        # FW-BUG-06: Upscale small frames so the shorter side is at least 512px before detection
        if img_w < 512 or img_h < 512:
            if img_w <= img_h:
                new_h, new_w = int(512 * img_h / img_w), 512
            else:
                new_h, new_w = 512, int(512 * img_w / img_h)

            # FW-ROBUST-2: respect the user's interpolation setting rather than
            # always using the default (NEAREST / BILINEAR depending on build)
            # FW-PERF-08 / FW-MEM-02: LRU-bounded cache of v2.Resize objects to avoid
            # re-constructing the same transform on every frame (max 16 entries).
            _up_key = (new_h, new_w, self.worker.interpolation_scaleback, False)
            if _up_key in self.worker._resize_cache:
                self.worker._resize_cache.move_to_end(_up_key)
            else:
                if len(self.worker._resize_cache) >= self.worker._RESIZE_CACHE_MAX:
                    self.worker._resize_cache.popitem(last=False)
                self.worker._resize_cache[_up_key] = v2.Resize(
                    (new_h, new_w),
                    interpolation=self.worker.interpolation_scaleback,
                    antialias=False,
                )
            img = self.worker._resize_cache[_up_key](img)
            scale_applied = True

        # Manual Rotation
        # FW-BUG-FIX: Store pre- and post-rotation dimensions to accurately
        # reverse the affine transform later without accumulating black borders.
        pre_rot_h, pre_rot_w = img.shape[1], img.shape[2]
        manual_rot_enabled = bool(control["ManualRotationEnableToggle"])
        manual_rot_angle = (
            int(control.get("ManualRotationAngleSlider", 0)) % 360
            if manual_rot_enabled
            else 0
        )

        if manual_rot_enabled and manual_rot_angle != 0:
            if manual_rot_angle in (90, 180, 270):
                img = torch.rot90(
                    img, k=manual_rot_angle // 90, dims=(1, 2)
                ).contiguous()
            else:
                img = v2.functional.rotate(
                    img,
                    angle=control["ManualRotationAngleSlider"],
                    interpolation=v2.InterpolationMode.BILINEAR,
                    expand=True,
                )

        post_rot_h, post_rot_w = img.shape[1], img.shape[2]

        # Compute exact rotated-space original dimensions for scaling Feeder KPS
        if manual_rot_angle % 180 == 90:
            orig_rot_w, orig_rot_h = float(img_h), float(img_w)
        elif manual_rot_angle % 180 == 0:
            orig_rot_w, orig_rot_h = float(img_w), float(img_h)
        else:
            _rot_rad = math.radians(manual_rot_angle)
            _rot_ca, _rot_sa = abs(math.cos(_rot_rad)), abs(math.sin(_rot_rad))
            orig_rot_w = img_w * _rot_ca + img_h * _rot_sa
            orig_rot_h = img_h * _rot_ca + img_w * _rot_sa

        # Upscale Feeder KPS AFTER ManualRotation using the rotated-space dimensions
        # (SequentialDetector outputs rotated-space coords when ManualRotation is active).
        if scale_applied and self.worker.precomputed_bboxes is not None:
            ratio_w = post_rot_w / float(max(orig_rot_w, 1.0))
            ratio_h = post_rot_h / float(max(orig_rot_h, 1.0))

            self.worker.precomputed_bboxes = [
                b.copy() for b in self.worker.precomputed_bboxes
            ]
            for b in self.worker.precomputed_bboxes:
                b[0] *= ratio_w
                b[2] *= ratio_w
                b[1] *= ratio_h
                b[3] *= ratio_h

            if self.worker.precomputed_kpss_5 is not None:
                self.worker.precomputed_kpss_5 = [
                    k.copy() for k in self.worker.precomputed_kpss_5
                ]
                for k in self.worker.precomputed_kpss_5:
                    k[:, 0] *= ratio_w
                    k[:, 1] *= ratio_h

            if self.worker.precomputed_kpss is not None:
                self.worker.precomputed_kpss = [
                    k.copy() if k is not None else None
                    for k in self.worker.precomputed_kpss
                ]
                for k in self.worker.precomputed_kpss:
                    if k is not None:
                        k[:, 0] *= ratio_w
                        k[:, 1] *= ratio_h

            if self.worker.precomputed_kpss_203 is not None:
                self.worker.precomputed_kpss_203 = [
                    k.copy() if k is not None else None
                    for k in self.worker.precomputed_kpss_203
                ]
                for k in self.worker.precomputed_kpss_203:
                    if k is not None:
                        k[:, 0] *= ratio_w
                        k[:, 1] *= ratio_h

            _pre_all_b = getattr(self.worker, "precomputed_all_bboxes", None)
            if _pre_all_b is not None and len(_pre_all_b) > 0:
                _scaled_all_b = np.asarray(_pre_all_b, dtype=np.float32).copy()
                _scaled_all_b[:, [0, 2]] *= ratio_w
                _scaled_all_b[:, [1, 3]] *= ratio_h
                self.worker.precomputed_all_bboxes = _scaled_all_b

            _pre_all_k5 = getattr(self.worker, "precomputed_all_kpss_5", None)
            if _pre_all_k5 is not None and len(_pre_all_k5) > 0:
                _scaled_all_k5 = np.asarray(_pre_all_k5, dtype=np.float32).copy()
                _scaled_all_k5[:, :, 0] *= ratio_w
                _scaled_all_k5[:, :, 1] *= ratio_h
                self.worker.precomputed_all_kpss_5 = _scaled_all_k5

        # --- DETECTION PHASE ---
        # The workers are now "Stateless Render Engines". They no longer track time or state.
        # They consume perfectly sequenced and EMA-smoothed detections from the Feeder thread.

        # FW-ARCH-FIX / C-03: Flag to know if faces were vetted by the Sequential Detector.
        is_sequentially_tracked = (
            not self.worker.is_single_frame
            and self.worker.precomputed_bboxes is not None
        )

        # Whole-head boxes for this frame, shared by the 'hrffa' landmark pass and
        # YawNet. Bound here rather than inside the branch that fills it because only
        # one of the paths below runs, and the YawNet block later reads it either way.
        head_bboxes = None
        stateless_embs_pkg = None
        stateless_face_meta = None
        all_detected_bboxes_frame = None
        all_detected_kpss_5_frame = None

        if is_sequentially_tracked:
            # 1. Primary Path (Video/Webcam): Use the sequentially precomputed detections
            bboxes = self.worker.precomputed_bboxes
            kpss_5 = self.worker.precomputed_kpss_5
            kpss = self.worker.precomputed_kpss
            kpss_203 = self.worker.precomputed_kpss_203
            all_detected_bboxes_frame = getattr(
                self.worker, "precomputed_all_bboxes", None
            )
            all_detected_kpss_5_frame = getattr(
                self.worker, "precomputed_all_kpss_5", None
            )
            _seq_meta_hb = getattr(self.worker, "precomputed_face_metadata", None)
            _raw_hb = getattr(self.worker, "precomputed_head_bboxes", None)
            if (
                _raw_hb is None
                and isinstance(_seq_meta_hb, list)
                and _seq_meta_hb
                and isinstance(_seq_meta_hb[0], Mapping)
                and _seq_meta_hb[0].get("head_bboxes") is not None
            ):
                _raw_hb = _seq_meta_hb[0]["head_bboxes"]
            if _raw_hb is not None:
                head_bboxes = np.asarray(_raw_hb, dtype=np.float32).copy()
                if (
                    scale_applied
                    and head_bboxes.ndim == 2
                    and head_bboxes.shape[1] >= 4
                ):
                    head_bboxes[:, [0, 2]] *= post_rot_w / float(max(orig_rot_w, 1.0))
                    head_bboxes[:, [1, 3]] *= post_rot_h / float(max(orig_rot_h, 1.0))
        else:
            # 2. Single-Frame / Still-Image Path: prefer unified stateless SequentialDetector
            # so paused preview runs the exact same detection/landmark/203/head_bboxes logic
            # as playback and recording, keeping a concise fallback for minimal test harnesses.
            from app.processors.video_utils.sequential_detector import (
                SequentialDetector,
            )

            _seq_det_sf = (
                getattr(vp, "sequential_detector", None) if vp is not None else None
            )
            if isinstance(_seq_det_sf, SequentialDetector):
                _sf_bundle = _seq_det_sf.run_bundle(
                    frame_rgb=None,
                    frame_tensor=img,
                    local_control_for_worker=control,
                    local_params_for_worker=self.worker.parameters,
                    is_master_edit_active=edit_button_is_checked_global,
                    target_faces_override=target_faces_snapshot,
                    frame_number=getattr(self.worker, "frame_number", -1),
                    stateless=True,
                    skip_manual_rotation=True,
                )
                if _sf_bundle is not None:
                    bboxes = _sf_bundle.bboxes
                    kpss_5 = _sf_bundle.kpss_5
                    kpss = _sf_bundle.kpss
                    kpss_203 = _sf_bundle.kpss_203
                    head_bboxes = _sf_bundle.head_bboxes
                    stateless_embs_pkg = _sf_bundle.embeddings
                    stateless_face_meta = _sf_bundle.face_metadata
                    all_detected_bboxes_frame = _sf_bundle.all_detected_bboxes
                    all_detected_kpss_5_frame = _sf_bundle.all_detected_kpss_5
                else:
                    bboxes = np.empty((0, 4), dtype=np.float32)
                    kpss_5 = np.empty((0, 5, 2), dtype=np.float32)
                    kpss = np.empty((0, 68, 2), dtype=np.float32)
                    kpss_203 = np.empty((0, 203, 2), dtype=np.float32)
            else:
                use_landmark, landmark_mode, from_points = (
                    control.get("LandmarkDetectToggle", True),
                    control.get("LandmarkDetectModelSelection", "203"),
                    control.get("DetectFromPointsToggle", False),
                )

                requires_203 = False
                for face_params in self.worker.parameters.values():
                    if isinstance(
                        face_params, Mapping
                    ) and SequentialDetector._face_params_require_203(
                        face_params, edit_button_is_checked_global
                    ):
                        requires_203 = True
                        break

                show_bboxes = control.get(
                    "ShowAllDetectedFacesBBoxToggle", False
                ) or control.get("ShowByteTrackBBoxToggle", False)

                if len(target_faces_snapshot) == 0 and not show_bboxes:
                    bboxes = np.empty((0, 4), dtype=np.float32)
                    kpss_5 = np.empty((0, 5, 2), dtype=np.float32)
                    kpss = np.empty((0, 68, 2), dtype=np.float32)
                    kpss_203 = np.empty((0, 203, 2), dtype=np.float32)
                    has_valid_dense_kpss = False
                else:
                    detect_mode = str(
                        control.get("DetectorModelSelection", "RetinaFace")
                    )
                    detector_input_size = resolve_detector_input_size(
                        control, detect_mode
                    )
                    bboxes, kpss_5, kpss = self.worker.function_worker.run_detect(
                        img,
                        detect_mode,
                        max_num=control.get("MaxFacesToDetectSlider", 20),
                        score=control.get("DetectorScoreSlider", 50) / 100.0,
                        input_size=detector_input_size,
                        use_landmark_detection=use_landmark,
                        landmark_detect_mode=landmark_mode,
                        landmark_score=control.get("LandmarkDetectScoreSlider", 50)
                        / 100.0,
                        from_points=from_points,
                        rotation_angles=[0]
                        if not control.get("AutoRotationToggle", False)
                        else [0, 90, 180, 270],
                        use_mean_eyes=control.get("LandmarkMeanEyesToggle", False),
                        previous_detections=None,
                        bypass_bytetrack=True,
                    )

                    has_valid_dense_kpss = (
                        kpss is not None
                        and len(kpss) == len(bboxes)
                        and len(bboxes) > 0
                        and (
                            kpss[0].shape[0] > 5
                            or (
                                use_landmark
                                and str(landmark_mode) == "5"
                                and kpss[0].shape[0] == 5
                            )
                        )
                    )

                kpss_203 = None
                if requires_203:
                    kpss_203_list = []
                    can_reuse_step1_203 = (
                        has_valid_dense_kpss and landmark_mode == "203" and from_points
                    )

                    if bboxes is not None and len(bboxes) > 0:
                        for idx in range(len(bboxes)):
                            if can_reuse_step1_203:
                                kps_203_local = kpss[idx].copy()
                            else:
                                lm203_kwargs: dict[str, Any] = {
                                    "detect_mode": "203",
                                    "score": 0.5,
                                    "use_mean_eyes": control.get(
                                        "LandmarkMeanEyesToggle", False
                                    ),
                                    "from_points": True,
                                }
                                if len(bboxes) > 1:
                                    lm203_kwargs["neighbor_bboxes"] = [
                                        bboxes[j]
                                        for j in range(len(bboxes))
                                        if j != idx
                                    ]
                                lm_203_5, lm_203, _ = (
                                    self.worker.function_worker.run_detect_landmark(
                                        img,
                                        bboxes[idx],
                                        kpss_5[idx],
                                        **lm203_kwargs,
                                    )
                                )
                                kps_203_local = (
                                    lm_203
                                    if len(lm_203) > 0
                                    else np.zeros((203, 2), dtype=np.float32)
                                )

                                if (
                                    use_landmark
                                    and landmark_mode == "203"
                                    and from_points
                                    and not has_valid_dense_kpss
                                    and len(lm_203_5) > 0
                                    and faceutil.validate_refined_kps5(
                                        lm_203_5,
                                        face_bbox=bboxes[idx],
                                        original_kps5=kpss_5[idx],
                                        all_face_bboxes=bboxes,
                                        face_index=idx,
                                    )
                                ):
                                    kpss_5[idx] = lm_203_5

                            kpss_203_list.append(kps_203_local)
                    kpss_203 = np.array(kpss_203_list, dtype=object)

                if use_landmark and not has_valid_dense_kpss and len(bboxes) > 0:
                    from app.processors.face_detectors import FaceDetectors
                    from app.processors.face_landmark_detectors import (
                        assign_head_bboxes_to_faces,
                    )

                    kpss_list = []
                    assigned_heads_step3: list[np.ndarray | None] | None = None
                    if landmark_mode == "hrffa":
                        head_bboxes = (
                            self.worker.function_worker.run_detect_head_bboxes(img)
                        )
                        if head_bboxes is not None and len(head_bboxes) > 0:
                            assigned_heads_step3 = assign_head_bboxes_to_faces(
                                head_bboxes, bboxes
                            )
                    lm_score_std = (
                        float(control.get("LandmarkDetectScoreSlider", 50)) / 100.0
                    )
                    min_lm_score_std = max(0.20, lm_score_std * 0.5)
                    for idx in range(len(bboxes)):
                        if (
                            landmark_mode == "203"
                            and from_points
                            and kpss_203 is not None
                            and len(kpss_203) > idx
                        ):
                            kpss_list.append(kpss_203[idx])
                        else:
                            face_heads_arg = head_bboxes
                            if assigned_heads_step3 is not None:
                                h_i = assigned_heads_step3[idx]
                                face_heads_arg = (
                                    np.asarray([h_i], dtype=np.float32)
                                    if h_i is not None
                                    else np.empty((0, 5), dtype=np.float32)
                                )
                            lm_std_kwargs: dict[str, Any] = {
                                "detect_mode": landmark_mode,
                                "score": lm_score_std,
                                "use_mean_eyes": control.get(
                                    "LandmarkMeanEyesToggle", False
                                ),
                                "from_points": from_points,
                                "head_bboxes": face_heads_arg,
                            }
                            if len(bboxes) > 1:
                                lm_std_kwargs["neighbor_bboxes"] = [
                                    bboxes[j] for j in range(len(bboxes)) if j != idx
                                ]
                            lm_std_5, lm_std, lm_std_scores = (
                                self.worker.function_worker.run_detect_landmark(
                                    img,
                                    bboxes[idx],
                                    kpss_5[idx],
                                    **lm_std_kwargs,
                                )
                            )

                            if len(lm_std) > 0:
                                kpss_list.append(lm_std)
                                if len(
                                    lm_std_5
                                ) > 0 and FaceDetectors.should_replace_kps5(
                                    landmark_mode,
                                    lm_std_scores,
                                    None,
                                    refined_kps5=lm_std_5,
                                    face_bbox=bboxes[idx],
                                    original_kps5=kpss_5[idx],
                                    all_face_bboxes=bboxes,
                                    face_index=idx,
                                    min_landmark_score=min_lm_score_std,
                                ):
                                    kpss_5[idx] = lm_std_5
                            else:
                                kpss_list.append(
                                    np.zeros(
                                        (
                                            landmark_point_counts.get(landmark_mode, 5),
                                            2,
                                        ),
                                        dtype=np.float32,
                                    )
                                )
                    kpss = np.array(kpss_list, dtype=object)

        if (
            isinstance(kpss_5, np.ndarray)
            and kpss_5.shape[0] > 0
            or isinstance(kpss_5, list)
            and len(kpss_5) > 0
        ):
            safe_bboxes = cast(Any, bboxes)

            _kpss_list = cast(list, kpss) if kpss is not None else []
            _kpss_203_list = cast(list, kpss_203) if kpss_203 is not None else []
            _rec_model_name = control["RecognitionModelSelection"]
            _precomputed_embs_pkg = (
                getattr(self.worker, "precomputed_embeddings", None)
                if is_sequentially_tracked
                else stateless_embs_pkg
            )
            _precomputed_embs_list = (
                _precomputed_embs_pkg[1]
                if (
                    isinstance(_precomputed_embs_pkg, tuple)
                    and len(_precomputed_embs_pkg) == 2
                    and _precomputed_embs_pkg[0] == str(_rec_model_name)
                    and isinstance(_precomputed_embs_pkg[1], list)
                )
                else None
            )

            _precomputed_face_meta = (
                getattr(self.worker, "precomputed_face_metadata", None)
                if is_sequentially_tracked
                else stateless_face_meta
            )

            for i in range(len(kpss_5)):
                _bbox_i = safe_bboxes[i]
                if not is_detected_face_eligible_for_matching(
                    kpss_5[i], _bbox_i, self.worker._MIN_FACE_PIXELS
                ):
                    continue

                similarity_type = str("Auto")
                reused_emb = (
                    _precomputed_embs_list[i]
                    if (
                        _precomputed_embs_list is not None
                        and i < len(_precomputed_embs_list)
                    )
                    else None
                )
                if isinstance(reused_emb, np.ndarray) and reused_emb.size > 0:
                    face_emb = reused_emb
                else:
                    try:
                        face_emb, _ = self.worker.function_worker.run_recognize_direct(
                            img, kpss_5[i], similarity_type, _rec_model_name
                        )
                    except faceutil.FaceAlignmentError as error:
                        print(
                            f"[WARN] Frame {self.worker.frame_number}: "
                            f"skipping face {i + 1}: {error}"
                        )
                        continue

                kps_all_i = _kpss_list[i] if i < len(_kpss_list) else None
                # Extract the 203 points specifically
                kps_203_i = _kpss_203_list[i] if i < len(_kpss_203_list) else None
                meta_i = (
                    _precomputed_face_meta[i]
                    if (
                        isinstance(_precomputed_face_meta, list)
                        and i < len(_precomputed_face_meta)
                        and isinstance(_precomputed_face_meta[i], Mapping)
                    )
                    else {}
                )

                kps_5_copy = kpss_5[i].copy() if kpss_5[i] is not None else None
                det_faces_data_for_display.append(
                    {
                        "kps_5": kps_5_copy,
                        "raw_kps_5_for_neighbors": (
                            kps_5_copy.copy() if kps_5_copy is not None else None
                        ),
                        "kps_all": kps_all_i.copy() if kps_all_i is not None else None,
                        "kps_203": kps_203_i.copy() if kps_203_i is not None else None,
                        "embedding": face_emb,
                        "bbox": safe_bboxes[i].copy()
                        if safe_bboxes[i] is not None
                        else None,
                        "original_face": None,
                        "swap_mask": None,
                        "matched_target": None,
                        "track_id": meta_i.get("track_id"),
                        "locked_target_id": meta_i.get("locked_target_id"),
                        "match_status": meta_i.get("match_status"),
                        "match_score": meta_i.get("match_score"),
                        "landmarks_rejected": bool(
                            meta_i.get("landmarks_rejected", False)
                        ),
                    }
                )

        # Whole-head boxes for YawNet, detected once per FRAME rather than once per face
        # (the same reasoning as the hrffa pass in STEP 3 above: heads belong to the
        # frame). Reuses the boxes from that pass when it already ran, so 'hrffa'
        # landmark mode pays nothing extra and other modes pay one inference per frame.
        yawnet_enabled: bool = bool(
            control.get("LandmarkDetectToggle", True)
            and control.get("YawNetEnableToggle", False)
        )
        yawnet_min_kappa: float = float(
            control.get("YawNetMinKappaDecimalSlider", 0.0) or 0.0
        )
        head_bboxes_frame = head_bboxes
        if yawnet_enabled and det_faces_data_for_display and head_bboxes_frame is None:
            head_bboxes_frame = self.worker.function_worker.run_detect_head_bboxes(img)

        # Pre-calculate YawNet while img, face boxes, and head boxes are all still in
        # the same rotated/scaled working coordinate space. The overlay later draws
        # from these cached values after display-space transforms have been reversed.
        if yawnet_enabled and det_faces_data_for_display:
            from app.processors.face_landmark_detectors import (
                assign_head_bboxes_to_faces,
            )

            yawnet_assigned_heads: list[np.ndarray | None] | None = None
            if head_bboxes_frame is not None and len(head_bboxes_frame) > 0:
                valid_face_boxes = [
                    f["bbox"]
                    for f in det_faces_data_for_display
                    if f.get("bbox") is not None
                ]
                # Only run 1-to-1 exclusive assignment when multiple faces and multiple heads compete
                if len(valid_face_boxes) > 1 and len(head_bboxes_frame) > 1:
                    yawnet_assigned_heads = assign_head_bboxes_to_faces(
                        head_bboxes_frame, valid_face_boxes
                    )
            _yaw_box_idx = 0
            for _fface in det_faces_data_for_display:
                if _fface.get("bbox") is None:
                    continue
                _face_head_arg = head_bboxes_frame
                if yawnet_assigned_heads is not None and _yaw_box_idx < len(
                    yawnet_assigned_heads
                ):
                    _assigned_h = yawnet_assigned_heads[_yaw_box_idx]
                    _face_head_arg = (
                        np.asarray([_assigned_h], dtype=np.float32)
                        if _assigned_h is not None
                        else np.empty((0, 5), dtype=np.float32)
                    )
                _yaw_box_idx += 1
                _yaw_res = self.worker.function_worker.estimate_head_yaw(
                    img,
                    _fface["bbox"],
                    head_bboxes=_face_head_arg,
                    min_kappa=yawnet_min_kappa,
                )
                if _yaw_res is not None:
                    _fface["yawnet_deg"] = _yaw_res[0]

        # Swapping / Editing Loop (Hungarian 1-to-1 matching + Close-Face Isolation)
        if det_faces_data_for_display:
            _dp_obj = getattr(self.worker.main_window, "default_parameters", None)
            _dp_data = getattr(_dp_obj, "data", None)
            if isinstance(_dp_data, dict):
                with state_lock:
                    _frame_default_params: dict[str, Any] | None = dict(_dp_data)
            else:
                _frame_default_params = None

            matched_jobs = self._match_detected_faces_to_targets(
                det_faces_data_for_display,
                control,
                target_faces_snapshot,
                is_sequentially_tracked=is_sequentially_tracked,
                default_params_snapshot=_frame_default_params,
                state_lock=state_lock,
            )

            # Deterministic back-to-front z-order: smaller/farther faces swap first,
            # larger/foreground faces paint cleanly over them without confidence jitter.
            if len(matched_jobs) > 1:
                matched_jobs = self._sort_swap_jobs_back_to_front(matched_jobs)

            if matched_jobs and (
                swap_button_is_checked_global or edit_button_is_checked_global
            ):
                # Read-only source snapshot ONLY when >1 face is swapped in this frame
                # so Face 0's paste-back never contaminates Face 1's aligned input crop.
                immutable_source_frame: torch.Tensor | None = (
                    img.clone() if len(matched_jobs) > 1 else None
                )

                for fface, target_face, params in matched_jobs:
                    if stop_event.is_set():
                        break

                    ensure_target_face_kv_map(self.worker, target_face, control)

                    source_kps = _extract_first_source_kps(target_face, params)
                    raw_kps_5_before_adj = fface.get("raw_kps_5_for_neighbors")
                    if raw_kps_5_before_adj is None and fface["kps_5"] is not None:
                        raw_kps_5_before_adj = fface["kps_5"].copy()

                    fface["kps_5"] = keypoints_adjustments(
                        fface["kps_5"],
                        cast(dict, params),
                        source_kps=source_kps,
                    )

                    arcface_model = self.worker.function_worker.get_arcface_model(
                        params["SwapModelSelection"]
                    )
                    s_e = None
                    if (
                        swap_button_is_checked_global
                        and params["SwapModelSelection"] != "DeepFaceLive (DFM)"
                    ):
                        _reaging_on = params.get("FaceReagingEnableToggle", False)
                        _aged_emb = getattr(target_face, "aged_input_embedding", {})
                        if _reaging_on and _aged_emb:
                            s_e = _aged_emb.get(arcface_model)
                        else:
                            s_e = target_face.assigned_input_embedding.get(
                                arcface_model
                            )
                            if (
                                (s_e is None or getattr(s_e, "size", 0) == 0)
                                and getattr(target_face, "assigned_input_faces", None)
                                and hasattr(
                                    target_face,
                                    "calculate_assigned_input_embedding",
                                )
                            ):
                                target_face.calculate_assigned_input_embedding()
                                s_e = target_face.assigned_input_embedding.get(
                                    arcface_model
                                )
                        if s_e is not None and np.isnan(s_e).any():
                            s_e = None

                    # --- Early Exit for No-Op Swaps ---
                    _is_dfm = params["SwapModelSelection"] == "DeepFaceLive (DFM)"
                    _has_input = (s_e is not None) or _is_dfm
                    _force_swap = control.get("ForceSwapToggle", True)
                    if (
                        not _has_input
                        and not edit_button_is_checked_global
                        and not _force_swap
                    ):
                        continue

                    _aged_kv = getattr(target_face, "aged_kv_map", None)
                    _reaging_kv = (
                        _aged_kv
                        if params.get("FaceReagingEnableToggle", False)
                        and _aged_kv is not None
                        else target_face.assigned_kv_map
                    )
                    _rot_src = (
                        immutable_source_frame
                        if immutable_source_frame is not None
                        else img
                    )
                    _rot_src_opt = (
                        _rot_src
                        if control.get("ManualRotationEnableToggle", False)
                        and (
                            int(control.get("ManualRotationAngleSlider", 0)) % 360 != 0
                        )
                        else None
                    )
                    _params_for_swap = self.worker._apply_auto_mouth(
                        cast(dict, params),
                        target_face,
                        face_bbox=fface["bbox"],
                        bbox_frame_size=(int(img.shape[2]), int(img.shape[1])),
                        source_frame_chw=_rot_src_opt,
                        enable_iris=bool(_has_input),
                    )
                    _yawnet_deg: float | None = fface.get("yawnet_deg")
                    nearby_neighbors = self._collect_nearby_neighbor_kps5(
                        fface,
                        det_faces_data_for_display,
                        extra_all_bboxes=all_detected_bboxes_frame,
                        extra_all_kpss_5=all_detected_kpss_5_frame,
                    )
                    swap_extra_kwargs: dict[str, Any] = {}
                    if immutable_source_frame is not None:
                        swap_extra_kwargs["source_img_for_crop"] = (
                            immutable_source_frame
                        )
                    if nearby_neighbors:
                        swap_extra_kwargs["neighbor_faces_kps5"] = nearby_neighbors
                    if raw_kps_5_before_adj is not None:
                        swap_extra_kwargs["raw_kps_5"] = raw_kps_5_before_adj

                    _likeness_check = getattr(
                        self.worker, "is_likeness_capture_active", None
                    )
                    _capture_likeness = (
                        swap_button_is_checked_global
                        and _has_input
                        and callable(_likeness_check)
                        and _likeness_check(control)
                    )
                    _orig_likeness_crop = (
                        self.worker.capture_likeness_crop(
                            immutable_source_frame
                            if immutable_source_frame is not None
                            else img,
                            raw_kps_5_before_adj
                            if raw_kps_5_before_adj is not None
                            else fface["kps_5"],
                        )
                        if _capture_likeness
                        else None
                    )

                    try:
                        img, fface["original_face"], fface["swap_mask"] = (
                            self.worker.swap_core(
                                img,
                                fface["kps_5"],
                                fface["kps_all"],
                                kps_203=fface.get("kps_203"),
                                s_e=s_e,
                                t_e=target_face.get_embedding(arcface_model),
                                parameters=_params_for_swap,
                                control=control,
                                dfm_model_name=params["DFMModelSelection"],
                                kv_map=_reaging_kv,
                                yawnet_deg=_yawnet_deg,
                                **swap_extra_kwargs,
                            )
                        )
                        if edit_button_is_checked_global and any(
                            params[f]
                            for f in (
                                "FaceMakeupEnableToggle",
                                "HairMakeupEnableToggle",
                                "EyeBrowsMakeupEnableToggle",
                                "LipsMakeupEnableToggle",
                            )
                        ):
                            kps_for_makeup = (
                                fface.get("kps_203")
                                if fface.get("kps_203") is not None
                                else fface.get("kps_5")
                            )
                            img = (
                                self.worker.function_worker.swap_edit_face_core_makeup(
                                    img, kps_for_makeup, params, control
                                )
                            )
                        if _capture_likeness:
                            self.worker.record_likeness_sample(
                                str(target_face.face_id),
                                img,
                                fface["kps_5"],
                                orig_aligned=_orig_likeness_crop,
                                swap_model_name=str(
                                    params.get("SwapModelSelection", "")
                                ),
                            )
                    except Exception as e:
                        self._handle_swap_core_exception(e, "a face")
                        continue

                if immutable_source_frame is not None:
                    del immutable_source_frame

        # Undo Rotation / Scaling
        if control["ManualRotationEnableToggle"]:
            angle = control["ManualRotationAngleSlider"]
            angle_mod_inv = int(angle) % 360

            # FW-BUG-FIX 1: Exact zero-blur rot90 inverse for 90/180/270 deg;
            # reverse rotation WITH expand=True + center_crop for arbitrary angles.
            if angle_mod_inv in (90, 180, 270):
                img = torch.rot90(
                    img, k=((-angle_mod_inv) % 360) // 90, dims=(1, 2)
                ).contiguous()
            elif angle_mod_inv != 0:
                img = v2.functional.rotate(
                    img,
                    angle=-angle,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    expand=True,  # CRITICAL: Was False, causing the image to be truncated
                )
                img = v2.functional.center_crop(img, (pre_rot_h, pre_rot_w))

            # FW-MATH: Reverse the affine transform on all spatial coordinates.
            rad = math.radians(angle)
            cos_a, sin_a = math.cos(rad), math.sin(rad)

            cx_orig, cy_orig = pre_rot_w / 2.0, pre_rot_h / 2.0
            cx_rot, cy_rot = post_rot_w / 2.0, post_rot_h / 2.0

            for fface in det_faces_data_for_display:
                if fface.get("_rotation_rescaled"):
                    continue

                def unrotate_pts(pts):
                    if pts is None or len(pts) == 0:
                        return pts
                    # 1. Move origin to the rotated center
                    x0 = pts[:, 0] - cx_rot
                    y0 = pts[:, 1] - cy_rot

                    # 2. Apply 2D inverse rotation matrix (Clockwise in Y-down coordinate system)
                    # BUG FIX: The previous signs were inverted, causing points to rotate further away!
                    x1 = x0 * cos_a - y0 * sin_a
                    y1 = x0 * sin_a + y0 * cos_a

                    # 3. Move back to the original image center
                    pts[:, 0] = x1 + cx_orig
                    pts[:, 1] = y1 + cy_orig
                    return pts

                # Bounding box requires converting to 4 corners, un-rotating, and getting min/max bounds
                if fface.get("bbox") is not None:
                    x1, y1, x2, y2 = fface["bbox"]
                    corners = np.array(
                        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
                    )
                    unrot_corners = unrotate_pts(corners)
                    fface["bbox"][0] = np.min(unrot_corners[:, 0])
                    fface["bbox"][1] = np.min(unrot_corners[:, 1])
                    fface["bbox"][2] = np.max(unrot_corners[:, 0])
                    fface["bbox"][3] = np.max(unrot_corners[:, 1])

                # Un-rotate all Keypoint Arrays
                if fface.get("kps_5") is not None:
                    fface["kps_5"] = unrotate_pts(fface["kps_5"])
                if fface.get("kps_all") is not None:
                    fface["kps_all"] = unrotate_pts(fface["kps_all"])
                if fface.get("kps_203") is not None:
                    fface["kps_203"] = unrotate_pts(fface["kps_203"])

                fface["_rotation_rescaled"] = True

        if scale_applied:
            # FW-QUAL-11: use renamed img_h/img_w variables
            # FW-PERF-08 / FW-MEM-02: LRU-bounded cache for the scale-back transform.
            _down_aa = (
                self.worker.interpolation_scaleback != v2.InterpolationMode.NEAREST
            )
            _down_key = (img_h, img_w, self.worker.interpolation_scaleback, _down_aa)
            if _down_key in self.worker._resize_cache:
                self.worker._resize_cache.move_to_end(_down_key)
            else:
                if len(self.worker._resize_cache) >= self.worker._RESIZE_CACHE_MAX:
                    self.worker._resize_cache.popitem(last=False)
                self.worker._resize_cache[_down_key] = v2.Resize(
                    (img_h, img_w),
                    interpolation=self.worker.interpolation_scaleback,
                    antialias=_down_aa,
                )
            img = self.worker._resize_cache[_down_key](img)

            ratio_w_down = img_w / new_w
            ratio_h_down = img_h / new_h

            for fface in det_faces_data_for_display:
                # Idempotency guard: the same fface dict can survive into a follow-up
                # refresh-frame call (e.g., when the user toggles a setting that
                # triggers refresh_frame). Re-applying the downscale would
                # double-shrink the bbox/kps and produce out-of-frame coordinates
                # that broke auto-mouth detection on stopped frames.
                if fface.get("_displayspace_rescaled"):
                    continue
                if fface.get("bbox") is not None:
                    fface["bbox"][0] *= ratio_w_down
                    fface["bbox"][2] *= ratio_w_down
                    fface["bbox"][1] *= ratio_h_down
                    fface["bbox"][3] *= ratio_h_down
                if fface.get("kps_5") is not None:
                    fface["kps_5"][:, 0] *= ratio_w_down
                    fface["kps_5"][:, 1] *= ratio_h_down
                if fface.get("kps_all") is not None:
                    fface["kps_all"][:, 0] *= ratio_w_down
                    fface["kps_all"][:, 1] *= ratio_h_down
                if fface.get("kps_203") is not None:
                    fface["kps_203"][:, 0] *= ratio_w_down
                    fface["kps_203"][:, 1] *= ratio_h_down
                fface["_displayspace_rescaled"] = True

        processed_tensor_rgb_uint8 = img

        # --- Face Detailer (small-face magnify-and-restore post-pass) ---
        # Runs on the finished frame at display resolution, before debug
        # overlays. Skipped while mask/compare views are active so those
        # diagnostic views keep showing the raw swap output.
        if (
            control.get("FaceDetailerEnableToggle", False)
            and not self.worker.is_view_face_mask
            and not self.worker.is_view_face_compare
        ):
            try:
                processed_tensor_rgb_uint8 = (
                    self.worker.function_worker.apply_face_detailer(
                        processed_tensor_rgb_uint8, control
                    )
                )
            except Exception as e:  # noqa: BLE001 - optional post-pass must not drop a frame
                print(f"[ERROR] Face detailer pass failed: {e}")

        # --- Overlays ---
        if control["ShowAllDetectedFacesBBoxToggle"] and det_faces_data_for_display:
            processed_tensor_rgb_uint8 = draw_bounding_boxes_on_detected_faces(
                processed_tensor_rgb_uint8, det_faces_data_for_display
            )

        if control.get("ShowByteTrackBBoxToggle", False) and det_faces_data_for_display:
            processed_tensor_rgb_uint8 = draw_bounding_boxes_on_detected_faces(
                processed_tensor_rgb_uint8,
                det_faces_data_for_display,
                color_rgb=[255, 165, 0],
            )

        if control["ShowLandmarksEnableToggle"] and det_faces_data_for_display:
            landmarks_data = self._resolve_landmarks_to_draw(
                det_faces_data_for_display, control
            )
            if landmarks_data:
                temp_permuted = processed_tensor_rgb_uint8.permute(1, 2, 0)
                temp_permuted = paint_landmarks_on_image(temp_permuted, landmarks_data)
                processed_tensor_rgb_uint8 = temp_permuted.permute(2, 0, 1)

        if (
            control.get("ShowYawNetRingToggle", False)
            and yawnet_enabled
            and det_faces_data_for_display
        ):
            processed_tensor_rgb_uint8 = draw_head_yaw_ring_on_faces(
                processed_tensor_rgb_uint8, det_faces_data_for_display
            )

        compare_mode_active = (
            self.worker.is_view_face_mask or self.worker.is_view_face_compare
        )
        if compare_mode_active and det_faces_data_for_display:
            processed_tensor_rgb_uint8 = self.get_compare_faces_image(
                processed_tensor_rgb_uint8, det_faces_data_for_display, control
            )

        return processed_tensor_rgb_uint8

    def _resolve_landmarks_to_draw(self, det_faces_data: list, control: dict) -> list:
        """
        Helper to determine which landmarks to draw and in what color based on matches.
        """
        landmarks_to_draw = []
        for fface_data in det_faces_data:
            # FW-BUG-09: use cached matched_target if available to avoid re-running match
            cached_tgt = fface_data.get("matched_target")
            if cached_tgt is not None:
                _state_lock = getattr(
                    self.worker.video_processor, "state_lock", self.worker.lock
                )
                with _state_lock:
                    _default_params = dict(
                        self.worker.main_window.default_parameters.data
                    )
                _face_id_1 = getattr(cached_tgt, "face_id", None)
                face_specific: dict = cast(
                    dict,
                    self.worker.parameters.get(str(_face_id_1), {})  # type: ignore[arg-type]
                    if _face_id_1 is not None
                    else {},
                )
                matched_params = ParametersDict(dict(face_specific), _default_params)
            else:
                _, matched_params, _ = self.worker._find_best_target_match(
                    fface_data["embedding"], control
                )
            if matched_params:
                use_adj = matched_params.get("LandmarksPositionAdjEnableToggle", False)

                kps_203 = fface_data.get("kps_203")
                kps_all = fface_data.get("kps_all")
                kps_5 = fface_data.get("kps_5")

                if use_adj:
                    # Manual Adjustment Mode: always force 5 points
                    keypoints = kps_5
                    kcolor = (255, 0, 0)  # BGR: Blue
                else:
                    # Smart Cascade: From most detailed to least detailed
                    if kps_all is not None and len(kps_all) > 5:
                        keypoints = kps_all
                        kcolor = (
                            0,
                            255,
                            255,
                        )  # BGR: Yellow (Standard dense model chosen in UI)
                    elif kps_203 is not None and len(kps_203) == 203:
                        keypoints = kps_203
                        kcolor = (
                            0,
                            165,
                            255,
                        )  # BGR: Orange (Indicates advanced tools triggered the 203 points)
                    else:
                        keypoints = kps_5
                        kcolor = (0, 255, 0)  # BGR: Green (Base 5 points model)

                if keypoints is not None:
                    landmarks_to_draw.append({"kps": keypoints, "color": kcolor})

        return landmarks_to_draw

    def get_compare_faces_image(
        self, img: torch.Tensor, det_faces_data: list, control: dict
    ) -> torch.Tensor:
        """
        Builds a side-by-side comparison image for all detected faces.

        For each detected face that has a matched target, creates a horizontal strip
        containing: [original_face | swapped_face | swap_mask (if available)].
        All strips are vertically stacked and returned as a single CHW tensor.
        Returns the original *img* unchanged if no matched faces are found.
        """
        imgs_to_vstack = []
        for _, fface in enumerate(det_faces_data):
            # FW-BUG-09 / FW-PERF-01/02/03: use cached match result when available
            cached_tgt = fface.get("matched_target")
            if cached_tgt is not None:
                vp_cmp = getattr(self.worker, "video_processor", None)
                cmp_lock = getattr(vp_cmp, "state_lock", None) or self.worker.lock
                with cmp_lock:
                    _default_params = dict(
                        self.worker.main_window.default_parameters.data
                    )
                _face_id_2 = getattr(cached_tgt, "face_id", None)
                face_specific: dict = cast(
                    dict,
                    self.worker.parameters.get(str(_face_id_2), {})  # type: ignore[arg-type]
                    if _face_id_2 is not None
                    else {},
                )
                parameters_for_face = ParametersDict(
                    dict(face_specific), _default_params
                )
                best_target_for_compare = cached_tgt
            else:
                best_target_for_compare, parameters_for_face, _ = (
                    self.worker._find_best_target_match(fface["embedding"], control)
                )
            if best_target_for_compare and parameters_for_face:
                modified_face = self.get_cropped_face_using_kps(
                    img, fface["kps_5"], cast(dict, parameters_for_face)
                )
                # FW-PERF-03: skip enhance_core in compare view — diagnostic only,
                # enhancement is too expensive to run twice per face.
                imgs_to_cat_horizontally = []
                original_face_from_swap_core = fface.get("original_face")
                if original_face_from_swap_core is not None:
                    imgs_to_cat_horizontally.append(
                        original_face_from_swap_core.permute(2, 0, 1)
                    )
                imgs_to_cat_horizontally.append(modified_face)
                swap_mask_from_swap_core = fface.get("swap_mask")
                if swap_mask_from_swap_core is not None:
                    mask_chw = swap_mask_from_swap_core.permute(2, 0, 1)
                    if mask_chw.shape[0] == 1:
                        mask_chw = mask_chw.repeat(3, 1, 1)
                    imgs_to_cat_horizontally.append(mask_chw)
                if imgs_to_cat_horizontally:
                    min_h = min(t.shape[1] for t in imgs_to_cat_horizontally)
                    resized_imgs_to_cat = []
                    for t_img in imgs_to_cat_horizontally:
                        if t_img.shape[1] != min_h:
                            aspect_ratio = t_img.shape[2] / t_img.shape[1]
                            new_w = (
                                int(min_h * aspect_ratio)
                                if aspect_ratio > 0
                                else t_img.shape[2]
                            )
                            resized_imgs_to_cat.append(
                                v2.Resize((min_h, new_w), antialias=True)(t_img)
                            )
                        else:
                            resized_imgs_to_cat.append(t_img)
                    imgs_to_vstack.append(torch.cat(resized_imgs_to_cat, dim=2))

        if imgs_to_vstack:
            max_width_for_vstack = max(
                img_strip.size(2) for img_strip in imgs_to_vstack
            )
            padded_strips_for_vstack = [
                torch.nn.functional.pad(
                    img_strip, (0, max_width_for_vstack - img_strip.size(2), 0, 0)
                )
                for img_strip in imgs_to_vstack
            ]
            return torch.cat(padded_strips_for_vstack, dim=1)
        return img

    @torch.no_grad()
    def get_cropped_face_using_kps(
        self,
        img: torch.Tensor,
        kps_5: np.ndarray,
        parameters: dict,
        interp_mode: str = "bilinear",
    ) -> torch.Tensor:
        """
        Aligns and crops a 512x512 face patch from *img* using the 5-point keypoints.
        OPTIMIZED: Uses Kornia to warp directly on the GPU, avoiding CPU decomposition.

        Args:
            img:         Full-frame CHW uint8 tensor.
            kps_5:       5-point facial keypoints (numpy array, shape [5, 2]).
            parameters:  Per-face parameter dict containing at least ``SwapModelSelection``.
            interp_mode: Interpolation mode for warp_affine (e.g. "bilinear" or "bicubic").

        Returns:
            CHW uint8 tensor of shape [3, 512, 512].
        """
        tform = self.worker.get_face_similarity_tform(
            parameters["SwapModelSelection"], kps_5
        )

        M_np = cast(np.ndarray, tform.params)[0:2]
        roi_info = faceutil.compute_forward_warp_roi(
            M_np, int(img.shape[-2]), int(img.shape[-1]), 512, 512, pad=4
        )
        if roi_info is not None:
            rx1, ry1, rx2, ry2, M_roi = roi_info
            src_slice = (
                img[:, ry1:ry2, rx1:rx2]
                if img.dim() == 3
                else img[:, :, ry1:ry2, rx1:rx2]
            )
            img_b = src_slice.unsqueeze(0) if src_slice.dim() == 3 else src_slice
            M_use = M_roi
        else:
            img_b = img.unsqueeze(0) if img.dim() == 3 else img
            M_use = M_np

        # Cast only the localized ROI to float32 for fast GPU affine warp
        img_b_float = img_b.float()

        face_512_aligned = faceutil.warp_affine_fast(
            img_b_float,
            M_use,
            dsize=(512, 512),
            mode=interp_mode,
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)

        # Convert back to original dtype (uint8); clamp bicubic overshoot/undershoot first.
        if img.dtype == torch.uint8:
            face_512_aligned = face_512_aligned.clamp_(0.0, 255.0)
        return face_512_aligned.to(img.dtype)

    # ------------------------------------------------------------------
    # CPU-Resident ROI Fast Path (Avoids full-frame HD/4K GPU transfers)
    # ------------------------------------------------------------------

    @staticmethod
    def _upload_cpu_roi(
        frame_rgb: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        device: Any,
    ) -> torch.Tensor:
        roi_np = np.ascontiguousarray(frame_rgb[y1:y2, x1:x2])
        return (
            torch.from_numpy(roi_np)
            .to(device, non_blocking=True)
            .permute(2, 0, 1)
            .contiguous()
        )

    @staticmethod
    def _shift_points(
        pts: np.ndarray | None, dx: float, dy: float
    ) -> np.ndarray | None:
        if pts is None or not isinstance(pts, np.ndarray) or pts.size == 0:
            return pts
        shifted = pts.astype(np.float32, copy=True)
        # Preserve all-zero landmark sentinels so downstream `not np.all(kps == 0)`
        # checks do not mistake shifted (-ux1, -uy1) coordinates for valid landmarks.
        if np.all(shifted == 0):
            return shifted
        shifted[..., 0] += dx
        shifted[..., 1] += dy
        return shifted

    @staticmethod
    def _shift_bbox(bbox: np.ndarray, dx: float, dy: float) -> np.ndarray:
        shifted = np.asarray(bbox, dtype=np.float32).copy()
        shifted[0] += dx
        shifted[2] += dx
        shifted[1] += dy
        shifted[3] += dy
        return shifted

    def _compute_swap_union_roi(
        self,
        frame_h: int,
        frame_w: int,
        kps_5: np.ndarray,
        params: Any,
        edit_button_is_checked_global: bool,
        kps_for_makeup: np.ndarray | None,
    ) -> tuple[int, int, int, int] | None:
        """Computes the tight [x1, y1, x2, y2] ROI covering swap_core + optional makeup."""
        swapper_model = params["SwapModelSelection"]
        tform = self.worker.get_face_similarity_tform(swapper_model, kps_5)
        M_fwd = cast(np.ndarray, tform.params)[0:2]
        M_inv_np = cast(np.ndarray, tform.inverse.params)

        _compat_arcface = frozenset(
            {
                "Inswapper128",
                "AlphaFace",
                "InStyleSwapper256 Version A",
                "InStyleSwapper256 Version B",
                "InStyleSwapper256 Version C",
            }
        )
        _roi_uses_alphaface = (swapper_model == "AlphaFace") or (
            bool(params.get("SecondarySwapperEnableToggle", False))
            and params.get("SecondarySwapModelSelection", "AlphaFace") == "AlphaFace"
            and swapper_model in _compat_arcface
        )
        if params.get("FaceAdjEnableToggle", False) and _roi_uses_alphaface:
            scale_val = 1.0 + (params.get("FaceScaleAmountSlider", 0) / 100.0)
            if scale_val > 1.0:
                scale_matrix = np.array(
                    [
                        [scale_val, 0.0, 256.0 * (1.0 - scale_val)],
                        [0.0, scale_val, 256.0 * (1.0 - scale_val)],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                M_inv_np = M_inv_np @ scale_matrix

        bounds: list[tuple[int, int, int, int]] = []
        fwd_roi = faceutil.compute_forward_warp_roi(
            M_fwd, frame_h, frame_w, 512, 512, pad=6
        )
        if fwd_roi is not None:
            bounds.append(fwd_roi[:4])
        inv_roi = faceutil.compute_inverse_paste_roi(
            M_inv_np, 512, 512, frame_h, frame_w, pad=6
        )
        if inv_roi is not None:
            bounds.append(inv_roi[:4])

        makeup_active = edit_button_is_checked_global and any(
            params[f]
            for f in (
                "FaceMakeupEnableToggle",
                "HairMakeupEnableToggle",
                "EyeBrowsMakeupEnableToggle",
                "LipsMakeupEnableToggle",
            )
        )
        if makeup_active and kps_for_makeup is not None and len(kps_for_makeup) >= 5:
            try:
                M_o2c, M_c2o = faceutil._estimate_similar_transform_from_pts(
                    kps_for_makeup,
                    dsize=512,
                    scale=params["FaceEditorCropScaleDecimalSlider"],
                    vy_ratio=params["FaceEditorVYRatioDecimalSlider"],
                )
                mk_fwd = faceutil.compute_forward_warp_roi(
                    M_o2c, frame_h, frame_w, 512, 512, pad=6
                )
                if mk_fwd is not None:
                    bounds.append(mk_fwd[:4])
                mk_inv = faceutil.compute_inverse_paste_roi(
                    M_c2o, 512, 512, frame_h, frame_w, pad=6
                )
                if mk_inv is not None:
                    bounds.append(mk_inv[:4])
            except Exception:
                # Fallback to full frame if makeup transform estimation fails
                return 0, 0, frame_w, frame_h

        if not bounds:
            return None

        x1 = max(0, min(b[0] for b in bounds))
        y1 = max(0, min(b[1] for b in bounds))
        x2 = min(frame_w, max(b[2] for b in bounds))
        y2 = min(frame_h, max(b[3] for b in bounds))
        if (x2 - x1) < 2 or (y2 - y1) < 2:
            return None
        return x1, y1, x2, y2

    @torch.no_grad()
    def process_standard_frame_roi_cpu(
        self,
        frame_rgb: np.ndarray,
        control: dict,
        stop_event: threading.Event,
    ) -> np.ndarray:
        """
        ROI-only GPU path for standard flat frames >= 512px without full-frame GPU passes.

        Keeps the full HD/4K frame in CPU RAM and uploads/downloads ONLY tight face ROIs
        to/from VRAM for detection, recognition, landmarking, swapping, and makeup.
        Returns a C-contiguous BGR uint8 numpy array ready for display/encoding.
        """
        # M-03: Prefer snapshotted control flags and shared vp.state_lock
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

        vp = getattr(self.worker, "video_processor", None)
        state_lock = getattr(vp, "state_lock", None) or self.worker.lock
        with state_lock:
            target_faces_snapshot = dict(self.worker.main_window.target_faces)

        img_h, img_w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
        device = self.worker.models_processor.device
        is_sequentially_tracked = (
            not self.worker.is_single_frame
            and self.worker.precomputed_bboxes is not None
        )

        det_faces_data_for_display: list[dict[str, Any]] = []
        stateless_embs_pkg_roi = None
        stateless_face_meta_roi = None
        all_detected_bboxes_roi = None
        all_detected_kpss_5_roi = None

        if is_sequentially_tracked:
            bboxes = self.worker.precomputed_bboxes
            kpss_5 = self.worker.precomputed_kpss_5
            kpss = self.worker.precomputed_kpss
            kpss_203 = self.worker.precomputed_kpss_203
            all_detected_bboxes_roi = getattr(
                self.worker, "precomputed_all_bboxes", None
            )
            all_detected_kpss_5_roi = getattr(
                self.worker, "precomputed_all_kpss_5", None
            )
        else:
            # Single-frame scrubbing / still image: prefer unified stateless SequentialDetector
            if len(target_faces_snapshot) == 0:
                return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            from app.processors.video_utils.sequential_detector import (
                SequentialDetector,
            )

            _seq_det_roi = (
                getattr(vp, "sequential_detector", None) if vp is not None else None
            )
            if isinstance(_seq_det_roi, SequentialDetector):
                _roi_bundle = _seq_det_roi.run_bundle(
                    frame_rgb=frame_rgb,
                    frame_tensor=None,
                    local_control_for_worker=control,
                    local_params_for_worker=self.worker.parameters,
                    is_master_edit_active=edit_button_is_checked_global,
                    target_faces_override=target_faces_snapshot,
                    frame_number=getattr(self.worker, "frame_number", -1),
                    stateless=True,
                    skip_manual_rotation=True,
                )
                if _roi_bundle is not None:
                    bboxes = _roi_bundle.bboxes
                    kpss_5 = _roi_bundle.kpss_5
                    kpss = _roi_bundle.kpss
                    kpss_203 = _roi_bundle.kpss_203
                    stateless_embs_pkg_roi = _roi_bundle.embeddings
                    stateless_face_meta_roi = _roi_bundle.face_metadata
                    all_detected_bboxes_roi = _roi_bundle.all_detected_bboxes
                    all_detected_kpss_5_roi = _roi_bundle.all_detected_kpss_5
                else:
                    bboxes = np.empty((0, 4), dtype=np.float32)
                    kpss_5 = np.empty((0, 5, 2), dtype=np.float32)
                    kpss = np.empty((0, 68, 2), dtype=np.float32)
                    kpss_203 = np.empty((0, 203, 2), dtype=np.float32)
            else:
                use_landmark = control.get("LandmarkDetectToggle", True)
                landmark_mode = control.get("LandmarkDetectModelSelection", "203")
                from_points = control.get("DetectFromPointsToggle", False)

                requires_203 = False
                for face_params in self.worker.parameters.values():
                    if isinstance(
                        face_params, Mapping
                    ) and SequentialDetector._face_params_require_203(
                        face_params, edit_button_is_checked_global
                    ):
                        requires_203 = True
                        break

                detect_mode = str(control.get("DetectorModelSelection", "RetinaFace"))
                detector_input_size = resolve_detector_input_size(control, detect_mode)
                target_det_side = (
                    640
                    if (
                        landmark_mode == "hrffa"
                        or detect_mode not in ("RetinaFace", "SCRFD")
                        or detector_input_size[0] >= 640
                    )
                    else 512
                )
                if max(img_h, img_w) > target_det_side:
                    pre_scale = target_det_side / float(max(img_h, img_w))
                    det_w = max(1, int(round(img_w * pre_scale)))
                    det_h = max(1, int(round(img_h * pre_scale)))
                    scale_x = det_w / float(img_w)
                    scale_y = det_h / float(img_h)
                    det_rgb = cv2.resize(
                        frame_rgb, (det_w, det_h), interpolation=cv2.INTER_AREA
                    )
                else:
                    scale_x = 1.0
                    scale_y = 1.0
                    det_rgb = frame_rgb

                det_tensor = (
                    torch.from_numpy(np.ascontiguousarray(det_rgb))
                    .to(device, non_blocking=True)
                    .permute(2, 0, 1)
                    .contiguous()
                )
                bboxes, kpss_5, _ = self.worker.function_worker.run_detect(
                    det_tensor,
                    detect_mode,
                    max_num=control.get("MaxFacesToDetectSlider", 20),
                    score=control.get("DetectorScoreSlider", 50) / 100.0,
                    input_size=detector_input_size,
                    use_landmark_detection=False,
                    from_points=from_points,
                    rotation_angles=[0]
                    if not control.get("AutoRotationToggle", False)
                    else [0, 90, 180, 270],
                    use_mean_eyes=control.get("LandmarkMeanEyesToggle", False),
                    previous_detections=None,
                    bypass_bytetrack=True,
                )

                if bboxes is not None and len(bboxes) > 0:
                    bboxes = np.asarray(bboxes, dtype=np.float32).copy()
                    kpss_5 = np.asarray(kpss_5, dtype=np.float32).copy()
                    if scale_x != 1.0 or scale_y != 1.0:
                        bboxes[:, [0, 2]] /= scale_x
                        bboxes[:, [1, 3]] /= scale_y
                        kpss_5[:, :, 0] /= scale_x
                        kpss_5[:, :, 1] /= scale_y

                head_bboxes = None
                if (
                    use_landmark
                    and landmark_mode == "hrffa"
                    and bboxes is not None
                    and len(bboxes) > 0
                ):
                    head_bboxes = self.worker.function_worker.run_detect_head_bboxes(
                        det_tensor
                    )
                    if (
                        head_bboxes is not None
                        and len(head_bboxes) > 0
                        and (scale_x != 1.0 or scale_y != 1.0)
                    ):
                        head_bboxes = np.asarray(head_bboxes, dtype=np.float32).copy()
                        head_bboxes[:, [0, 2]] /= scale_x
                        head_bboxes[:, [1, 3]] /= scale_y

                del det_tensor

                kpss = None
                kpss_203 = None
                if (
                    bboxes is not None
                    and len(bboxes) > 0
                    and (requires_203 or use_landmark)
                ):
                    from app.processors.face_detectors import FaceDetectors
                    from app.processors.face_landmark_detectors import (
                        assign_head_bboxes_to_faces,
                    )

                    assigned_heads_roi: list[np.ndarray | None] | None = None
                    if head_bboxes is not None and len(head_bboxes) > 0:
                        assigned_heads_roi = assign_head_bboxes_to_faces(
                            head_bboxes, bboxes
                        )
                    lm_score_roi = (
                        float(control.get("LandmarkDetectScoreSlider", 50)) / 100.0
                    )
                    min_lm_score_roi = max(0.20, lm_score_roi * 0.5)

                    kpss_203_list = []
                    kpss_list = []
                    for idx in range(len(bboxes)):
                        cur_bbox = bboxes[idx]
                        cur_kps5 = kpss_5[idx]
                        matching_heads = None
                        if assigned_heads_roi is not None:
                            h_i = assigned_heads_roi[idx]
                            if h_i is not None:
                                matching_heads = np.asarray([h_i], dtype=np.float32)

                        rx1, ry1, rx2, ry2 = faceutil.compute_face_box_roi(
                            img_h,
                            img_w,
                            bbox=cur_bbox,
                            kps=cur_kps5,
                            scale=3.0,
                            min_side=128,
                            extra_boxes=matching_heads,
                        )
                        roi_gpu = self._upload_cpu_roi(
                            frame_rgb, rx1, ry1, rx2, ry2, device
                        )
                        local_bbox = self._shift_bbox(cur_bbox, -rx1, -ry1)
                        local_kps5 = self._shift_points(cur_kps5, -rx1, -ry1)
                        local_heads = None
                        if matching_heads is not None:
                            local_heads = matching_heads.copy()
                            local_heads[:, [0, 2]] -= rx1
                            local_heads[:, [1, 3]] -= ry1
                        elif head_bboxes is not None and landmark_mode == "hrffa":
                            local_heads = np.empty((0, 5), dtype=np.float32)

                        local_neighbors = [
                            self._shift_bbox(bboxes[j], -rx1, -ry1)
                            for j in range(len(bboxes))
                            if j != idx
                        ]

                        kps_203_local = None
                        if requires_203:
                            lm203_roi_kwargs: dict[str, Any] = {
                                "detect_mode": "203",
                                "score": 0.5,
                                "use_mean_eyes": control.get(
                                    "LandmarkMeanEyesToggle", False
                                ),
                                "from_points": True,
                            }
                            if local_neighbors:
                                lm203_roi_kwargs["neighbor_bboxes"] = local_neighbors
                            lm_203_5, lm_203, _ = (
                                self.worker.function_worker.run_detect_landmark(
                                    roi_gpu,
                                    local_bbox,
                                    local_kps5,
                                    **lm203_roi_kwargs,
                                )
                            )
                            if len(lm_203) > 0:
                                kps_203_local = self._shift_points(
                                    np.asarray(lm_203, dtype=np.float32), rx1, ry1
                                )
                                if (
                                    use_landmark
                                    and landmark_mode == "203"
                                    and from_points
                                    and len(lm_203_5) > 0
                                ):
                                    cand_203_5 = self._shift_points(
                                        np.asarray(lm_203_5, dtype=np.float32), rx1, ry1
                                    )
                                    if faceutil.validate_refined_kps5(
                                        cand_203_5,
                                        face_bbox=cur_bbox,
                                        original_kps5=cur_kps5,
                                        all_face_bboxes=bboxes,
                                        face_index=idx,
                                    ):
                                        kpss_5[idx] = cand_203_5
                            else:
                                kps_203_local = np.zeros((203, 2), dtype=np.float32)
                            kpss_203_list.append(kps_203_local)

                        if use_landmark:
                            if (
                                landmark_mode == "203"
                                and from_points
                                and kps_203_local is not None
                                and isinstance(kps_203_local, np.ndarray)
                                and kps_203_local.shape == (203, 2)
                                and not np.all(kps_203_local == 0)
                            ):
                                kpss_list.append(kps_203_local)
                            else:
                                lm_std_roi_kwargs: dict[str, Any] = {
                                    "detect_mode": landmark_mode,
                                    "score": lm_score_roi,
                                    "use_mean_eyes": control.get(
                                        "LandmarkMeanEyesToggle", False
                                    ),
                                    "from_points": from_points,
                                    "head_bboxes": local_heads,
                                }
                                if local_neighbors:
                                    lm_std_roi_kwargs["neighbor_bboxes"] = (
                                        local_neighbors
                                    )
                                lm_std_5, lm_std, lm_std_scores = (
                                    self.worker.function_worker.run_detect_landmark(
                                        roi_gpu,
                                        local_bbox,
                                        local_kps5,
                                        **lm_std_roi_kwargs,
                                    )
                                )
                                if len(lm_std) > 0:
                                    kpss_list.append(
                                        self._shift_points(
                                            np.asarray(lm_std, dtype=np.float32),
                                            rx1,
                                            ry1,
                                        )
                                    )
                                    if len(lm_std_5) > 0:
                                        cand_std_5 = self._shift_points(
                                            np.asarray(lm_std_5, dtype=np.float32),
                                            rx1,
                                            ry1,
                                        )
                                        if FaceDetectors.should_replace_kps5(
                                            landmark_mode,
                                            lm_std_scores,
                                            None,
                                            refined_kps5=cand_std_5,
                                            face_bbox=cur_bbox,
                                            original_kps5=cur_kps5,
                                            all_face_bboxes=bboxes,
                                            face_index=idx,
                                            min_landmark_score=min_lm_score_roi,
                                        ):
                                            kpss_5[idx] = cand_std_5
                                else:
                                    kpss_list.append(
                                        np.zeros(
                                            (
                                                landmark_point_counts.get(
                                                    landmark_mode, 5
                                                ),
                                                2,
                                            ),
                                            dtype=np.float32,
                                        )
                                    )
                        del roi_gpu

                    if requires_203:
                        kpss_203 = np.array(kpss_203_list, dtype=object)
                    if use_landmark:
                        kpss = np.array(kpss_list, dtype=object)

        # --- Recognition Pass (ROI-only GPU uploads) ---
        if (
            isinstance(kpss_5, np.ndarray)
            and kpss_5.shape[0] > 0
            or isinstance(kpss_5, list)
            and len(kpss_5) > 0
        ):
            safe_bboxes = cast(Any, bboxes)
            _kpss_list = cast(list, kpss) if kpss is not None else []
            _kpss_203_list = cast(list, kpss_203) if kpss_203 is not None else []

            for i in range(len(kpss_5)):
                _bbox_i = safe_bboxes[i]
                if not is_detected_face_eligible_for_matching(
                    kpss_5[i], _bbox_i, self.worker._MIN_FACE_PIXELS
                ):
                    continue

                _rec_model_name = control["RecognitionModelSelection"]
                _precomputed_embs_pkg = (
                    getattr(self.worker, "precomputed_embeddings", None)
                    if is_sequentially_tracked
                    else stateless_embs_pkg_roi
                )
                reused_emb = (
                    _precomputed_embs_pkg[1][i]
                    if (
                        isinstance(_precomputed_embs_pkg, tuple)
                        and len(_precomputed_embs_pkg) == 2
                        and _precomputed_embs_pkg[0] == str(_rec_model_name)
                        and isinstance(_precomputed_embs_pkg[1], list)
                        and i < len(_precomputed_embs_pkg[1])
                    )
                    else None
                )
                if isinstance(reused_emb, np.ndarray) and reused_emb.size > 0:
                    face_emb = reused_emb
                else:
                    rx1, ry1, rx2, ry2 = faceutil.compute_face_box_roi(
                        img_h,
                        img_w,
                        bbox=_bbox_i,
                        kps=kpss_5[i],
                        scale=2.5,
                        min_side=128,
                    )
                    rec_roi_gpu = self._upload_cpu_roi(
                        frame_rgb, rx1, ry1, rx2, ry2, device
                    )
                    local_kps5_rec = self._shift_points(kpss_5[i], -rx1, -ry1)
                    try:
                        face_emb, _ = self.worker.function_worker.run_recognize_direct(
                            rec_roi_gpu, local_kps5_rec, "Auto", _rec_model_name
                        )
                    except faceutil.FaceAlignmentError as error:
                        print(
                            f"[WARN] Frame {self.worker.frame_number}: "
                            f"skipping face {i + 1}: {error}"
                        )
                        continue
                    finally:
                        del rec_roi_gpu

                kps_all_i = _kpss_list[i] if i < len(_kpss_list) else None
                kps_203_i = _kpss_203_list[i] if i < len(_kpss_203_list) else None
                _precomputed_face_meta_roi = (
                    getattr(self.worker, "precomputed_face_metadata", None)
                    if is_sequentially_tracked
                    else stateless_face_meta_roi
                )
                meta_i = (
                    _precomputed_face_meta_roi[i]
                    if (
                        isinstance(_precomputed_face_meta_roi, list)
                        and i < len(_precomputed_face_meta_roi)
                        and isinstance(_precomputed_face_meta_roi[i], Mapping)
                    )
                    else {}
                )
                kps_5_copy_roi = kpss_5[i].copy() if kpss_5[i] is not None else None

                det_faces_data_for_display.append(
                    {
                        "kps_5": kps_5_copy_roi,
                        "raw_kps_5_for_neighbors": (
                            kps_5_copy_roi.copy()
                            if kps_5_copy_roi is not None
                            else None
                        ),
                        "kps_all": kps_all_i.copy() if kps_all_i is not None else None,
                        "kps_203": kps_203_i.copy() if kps_203_i is not None else None,
                        "embedding": face_emb,
                        "bbox": safe_bboxes[i].copy()
                        if safe_bboxes[i] is not None
                        else None,
                        "original_face": None,
                        "swap_mask": None,
                        "matched_target": None,
                        "track_id": meta_i.get("track_id"),
                        "locked_target_id": meta_i.get("locked_target_id"),
                        "match_status": meta_i.get("match_status"),
                        "match_score": meta_i.get("match_score"),
                        "landmarks_rejected": bool(
                            meta_i.get("landmarks_rejected", False)
                        ),
                    }
                )

        if not det_faces_data_for_display:
            return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        out_bgr: np.ndarray | None = None

        def _run_face_swap_roi(
            fface: dict[str, Any],
            target_face: Any,
            params: Any,
        ) -> None:
            nonlocal out_bgr

            ensure_target_face_kv_map(self.worker, target_face, control)

            source_kps = _extract_first_source_kps(target_face, params)
            raw_kps_5_roi_before_adj = fface.get("raw_kps_5_for_neighbors")
            if raw_kps_5_roi_before_adj is None and fface["kps_5"] is not None:
                raw_kps_5_roi_before_adj = fface["kps_5"].copy()

            fface["kps_5"] = keypoints_adjustments(
                fface["kps_5"], cast(dict, params), source_kps=source_kps
            )

            arcface_model = self.worker.function_worker.get_arcface_model(
                params["SwapModelSelection"]
            )
            s_e = None
            if (
                swap_button_is_checked_global
                and params["SwapModelSelection"] != "DeepFaceLive (DFM)"
            ):
                _reaging_on = params.get("FaceReagingEnableToggle", False)
                _aged_emb = getattr(target_face, "aged_input_embedding", {})
                if _reaging_on and _aged_emb:
                    s_e = _aged_emb.get(arcface_model)
                else:
                    s_e = target_face.assigned_input_embedding.get(arcface_model)
                    if (
                        (s_e is None or getattr(s_e, "size", 0) == 0)
                        and getattr(target_face, "assigned_input_faces", None)
                        and hasattr(target_face, "calculate_assigned_input_embedding")
                    ):
                        target_face.calculate_assigned_input_embedding()
                        s_e = target_face.assigned_input_embedding.get(arcface_model)
                if s_e is not None and np.isnan(s_e).any():
                    s_e = None

            _is_dfm = params["SwapModelSelection"] == "DeepFaceLive (DFM)"
            _has_input = (s_e is not None) or _is_dfm
            _force_swap = control.get("ForceSwapToggle", True)
            if not _has_input and not edit_button_is_checked_global and not _force_swap:
                return

            _aged_kv = getattr(target_face, "aged_kv_map", None)
            _reaging_kv = (
                _aged_kv
                if params.get("FaceReagingEnableToggle", False) and _aged_kv is not None
                else target_face.assigned_kv_map
            )
            _params_for_swap = self.worker._apply_auto_mouth(
                cast(dict, params),
                target_face,
                face_bbox=fface["bbox"],
                enable_iris=bool(_has_input),
            )

            raw_kps_203 = fface.get("kps_203")
            has_valid_kps_203 = (
                raw_kps_203 is not None
                and isinstance(raw_kps_203, np.ndarray)
                and raw_kps_203.size > 0
                and not np.all(raw_kps_203 == 0)
            )
            kps_for_makeup = raw_kps_203 if has_valid_kps_203 else fface.get("kps_5")
            try:
                union_roi = self._compute_swap_union_roi(
                    img_h,
                    img_w,
                    fface["kps_5"],
                    _params_for_swap,
                    edit_button_is_checked_global,
                    kps_for_makeup,
                )
            except Exception as e:
                print(
                    f"[WARN] Standard ROI mode skipping face with degenerate geometry: {e}"
                )
                return
            if union_roi is None:
                return

            ux1, uy1, ux2, uy2 = union_roi
            clean_src_roi_gpu: torch.Tensor | None = None
            if out_bgr is None:
                roi_gpu = self._upload_cpu_roi(frame_rgb, ux1, uy1, ux2, uy2, device)
            else:
                src_roi_rgb = np.ascontiguousarray(out_bgr[uy1:uy2, ux1:ux2, ::-1])
                roi_gpu = self._upload_cpu_roi(
                    src_roi_rgb, 0, 0, ux2 - ux1, uy2 - uy1, device
                )
                # Read aligned face crops from untouched original frame pixels so an
                # earlier overlapping face paste never contaminates this face's swap.
                clean_src_roi_gpu = self._upload_cpu_roi(
                    frame_rgb, ux1, uy1, ux2, uy2, device
                )
            kps_5_local = self._shift_points(fface["kps_5"], -ux1, -uy1)
            raw_kps_5_local = self._shift_points(raw_kps_5_roi_before_adj, -ux1, -uy1)
            kps_all_local = self._shift_points(fface.get("kps_all"), -ux1, -uy1)
            kps_203_local = self._shift_points(raw_kps_203, -ux1, -uy1)

            nearby_neighbors_local = self._collect_nearby_neighbor_kps5(
                fface,
                det_faces_data_for_display,
                shift_xy=(-float(ux1), -float(uy1)),
                extra_all_bboxes=all_detected_bboxes_roi,
                extra_all_kpss_5=all_detected_kpss_5_roi,
            )
            roi_swap_extra: dict[str, Any] = {}
            if clean_src_roi_gpu is not None:
                roi_swap_extra["source_img_for_crop"] = clean_src_roi_gpu
            if nearby_neighbors_local:
                roi_swap_extra["neighbor_faces_kps5"] = nearby_neighbors_local
            if raw_kps_5_local is not None:
                roi_swap_extra["raw_kps_5"] = raw_kps_5_local

            _likeness_check_roi = getattr(
                self.worker, "is_likeness_capture_active", None
            )
            _capture_likeness_roi = (
                swap_button_is_checked_global
                and _has_input
                and callable(_likeness_check_roi)
                and _likeness_check_roi(control)
            )
            _orig_likeness_crop_roi = (
                self.worker.capture_likeness_crop(
                    clean_src_roi_gpu if clean_src_roi_gpu is not None else roi_gpu,
                    raw_kps_5_local if raw_kps_5_local is not None else kps_5_local,
                )
                if _capture_likeness_roi
                else None
            )

            try:
                roi_gpu, fface["original_face"], fface["swap_mask"] = (
                    self.worker.swap_core(
                        roi_gpu,
                        cast(np.ndarray, kps_5_local),
                        kps_all_local,
                        kps_203=kps_203_local,
                        s_e=s_e,
                        t_e=target_face.get_embedding(arcface_model),
                        parameters=_params_for_swap,
                        control=control,
                        dfm_model_name=params["DFMModelSelection"],
                        kv_map=_reaging_kv,
                        yawnet_deg=fface.get("yawnet_deg"),
                        **roi_swap_extra,
                    )
                )
                if edit_button_is_checked_global and any(
                    params[f]
                    for f in (
                        "FaceMakeupEnableToggle",
                        "HairMakeupEnableToggle",
                        "EyeBrowsMakeupEnableToggle",
                        "LipsMakeupEnableToggle",
                    )
                ):
                    mk_kps_local = kps_203_local if has_valid_kps_203 else kps_5_local
                    try:
                        roi_gpu = (
                            self.worker.function_worker.swap_edit_face_core_makeup(
                                roi_gpu, mk_kps_local, params, control
                            )
                        )
                    except Exception as mk_err:
                        print(
                            f"[WARN] Makeup pass failed in ROI mode (preserving swapped face): {mk_err}"
                        )
                if _capture_likeness_roi:
                    self.worker.record_likeness_sample(
                        str(target_face.face_id),
                        roi_gpu,
                        kps_5_local,
                        orig_aligned=_orig_likeness_crop_roi,
                        swap_model_name=str(params.get("SwapModelSelection", "")),
                    )

                if out_bgr is None:
                    out_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                out_bgr[uy1:uy2, ux1:ux2] = (
                    roi_gpu.flip(0)
                    .permute(1, 2, 0)
                    .contiguous()
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                )
            except Exception as e:
                self._handle_swap_core_exception(e, "ROI face")
            finally:
                del roi_gpu
                if clean_src_roi_gpu is not None:
                    del clean_src_roi_gpu

        # --- Swapping / Editing Loop ---
        _dp_obj_roi = getattr(self.worker.main_window, "default_parameters", None)
        _dp_data_roi = getattr(_dp_obj_roi, "data", None)
        if isinstance(_dp_data_roi, dict):
            with state_lock:
                _frame_default_params_roi: dict[str, Any] | None = dict(_dp_data_roi)
        else:
            _frame_default_params_roi = None

        matched_jobs_roi = self._match_detected_faces_to_targets(
            det_faces_data_for_display,
            control,
            target_faces_snapshot,
            is_sequentially_tracked=is_sequentially_tracked,
            default_params_snapshot=_frame_default_params_roi,
            state_lock=state_lock,
        )
        if len(matched_jobs_roi) > 1:
            matched_jobs_roi = self._sort_swap_jobs_back_to_front(matched_jobs_roi)

        if matched_jobs_roi and (
            swap_button_is_checked_global or edit_button_is_checked_global
        ):
            for fface, target_face, params in matched_jobs_roi:
                if stop_event.is_set():
                    break
                _run_face_swap_roi(fface, target_face, params)

        return (
            out_bgr
            if out_bgr is not None
            else cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        )

    def _match_detected_faces_to_targets(
        self,
        det_faces_data: list[dict[str, Any]],
        control: dict[str, Any],
        target_faces_snapshot: dict[Any, Any],
        *,
        is_sequentially_tracked: bool,
        default_params_snapshot: dict[str, Any] | None,
        state_lock: Any,
    ) -> list[tuple[dict[str, Any], Any, Any]]:
        """Match detected faces to targets using 1-to-1 Hungarian assignment on FrameWorker.

        Falls back to calling ``worker._find_best_target_match`` when running under
        lightweight unit-test doubles (SimpleNamespace/MagicMock) that mock only
        ``_find_best_target_match``.
        """
        only_best_match = bool(control.get("SwapOnlyBestMatchEnableToggle", False))
        for fface in det_faces_data:
            fface["matched_target"] = None

        has_custom_single_matcher = "_find_best_target_match" in getattr(
            self.worker, "__dict__", {}
        )
        has_real_assigner = (
            not has_custom_single_matcher
            and callable(getattr(type(self.worker), "_assign_faces_to_targets", None))
            and callable(
                getattr(
                    getattr(self.worker, "function_worker", None),
                    "findCosineDistance",
                    None,
                )
            )
        )
        if has_real_assigner:
            embeddings = [fface.get("embedding") for fface in det_faces_data]
            preferred_ids = [fface.get("locked_target_id") for fface in det_faces_data]
            rescued_ids = [
                fface.get("locked_target_id")
                if (is_sequentially_tracked and fface.get("match_status") == "rescued")
                else None
                for fface in det_faces_data
            ]
            assignments = self.worker._assign_faces_to_targets(
                embeddings,
                control,
                target_faces_snapshot=target_faces_snapshot,
                only_best_match=only_best_match,
                preferred_target_ids=preferred_ids,
                rescued_target_ids=rescued_ids,
                default_params_snapshot=default_params_snapshot,
            )
            matched_jobs: list[tuple[dict[str, Any], Any, Any]] = []
            for fface, (tgt, tgt_params, score) in zip(det_faces_data, assignments):
                if tgt is not None and tgt_params is not None:
                    fface["matched_target"] = tgt
                    fface["match_score"] = float(score)
                    matched_jobs.append((fface, tgt, tgt_params))
            self._assign_display_names_to_detected_faces(
                det_faces_data, target_faces_snapshot
            )
            return matched_jobs

        # Lightweight mock / legacy fallback path
        if only_best_match:
            per_face_matches = [
                self.worker._find_best_target_match(
                    fface["embedding"],
                    control,
                    target_faces_snapshot,
                    is_sequentially_tracked=is_sequentially_tracked,
                    default_params_snapshot=default_params_snapshot,
                )
                for fface in det_faces_data
            ]
            if default_params_snapshot is not None:
                _default_params = default_params_snapshot
            else:
                with state_lock:
                    _default_params = dict(
                        self.worker.main_window.default_parameters.data
                    )

            matched_jobs = []
            for _, target_face in target_faces_snapshot.items():
                face_id_str = str(target_face.face_id)
                params = ParametersDict(
                    self.worker.parameters.get(face_id_str, _default_params),
                    _default_params,
                )
                best_fface, best_score = None, -1.0
                for fface, (tgt, tgt_params, score) in zip(
                    det_faces_data, per_face_matches
                ):
                    if tgt and tgt.face_id == target_face.face_id:
                        is_rescued_this_target = (
                            is_sequentially_tracked
                            and fface.get("match_status") == "rescued"
                            and str(fface.get("locked_target_id")) == face_id_str
                        )
                        effective_threshold = (
                            0.0
                            if is_rescued_this_target
                            else tgt_params["SimilarityThresholdSlider"]
                        )
                        if score >= effective_threshold and score > best_score:
                            best_score = score
                            best_fface = fface
                if best_fface is not None:
                    best_fface["matched_target"] = target_face
                    best_fface["match_score"] = float(best_score)
                    matched_jobs.append((best_fface, target_face, params))
            self._assign_display_names_to_detected_faces(
                det_faces_data, target_faces_snapshot
            )
            return matched_jobs

        matched_jobs = []
        for fface in det_faces_data:
            best_target, params, score = self.worker._find_best_target_match(
                fface["embedding"],
                control,
                target_faces_snapshot,
                is_sequentially_tracked=is_sequentially_tracked,
                default_params_snapshot=default_params_snapshot,
            )
            fface["matched_target"] = best_target
            if best_target is not None:
                fface["match_score"] = float(score)
                matched_jobs.append((fface, best_target, params))
        self._assign_display_names_to_detected_faces(
            det_faces_data, target_faces_snapshot
        )
        return matched_jobs

    @staticmethod
    def _assign_display_names_to_detected_faces(
        det_faces_data: list[dict[str, Any]],
        target_faces_snapshot: dict[Any, Any] | None,
    ) -> None:
        """Assign friendly names ('Face 1', 'Unknown 1', ...) for bbox overlays."""
        target_display_names = build_target_face_display_names(target_faces_snapshot)
        unmatched_entries: list[tuple[float, int, dict[str, Any]]] = []
        for idx, fface in enumerate(det_faces_data):
            matched_target = fface.get("matched_target")
            if matched_target is not None:
                matched_fid = str(getattr(matched_target, "face_id", ""))
                fallback_name = (
                    str(getattr(matched_target, "display_name", "") or "").strip()
                    or "Face"
                )
                fface["display_name"] = target_display_names.get(
                    matched_fid, fallback_name
                )
            else:
                bbox = fface.get("bbox")
                left_x = (
                    float(bbox[0])
                    if bbox is not None and len(bbox) >= 4
                    else float(idx)
                )
                unmatched_entries.append((left_x, idx, fface))

        # Order unmatched faces left-to-right so Unknown 1/2 stay stable across frames
        unmatched_entries.sort(key=lambda item: (item[0], item[1]))
        for unknown_idx, (_, _, fface) in enumerate(unmatched_entries, start=1):
            fface["display_name"] = f"Unknown {unknown_idx}"

    @staticmethod
    def _sort_swap_jobs_back_to_front(
        swap_jobs: list[tuple[dict[str, Any], Any, Any]],
    ) -> list[tuple[dict[str, Any], Any, Any]]:
        """Sort multi-face swap jobs ascending by bbox area (foreground paints last)."""

        def _job_key(item: tuple[dict[str, Any], Any, Any]) -> tuple[float, int, float]:
            fface = item[0]
            bbox = fface.get("bbox")
            if bbox is not None and len(bbox) >= 4:
                area = max(0.0, float(bbox[2]) - float(bbox[0])) * max(
                    0.0, float(bbox[3]) - float(bbox[1])
                )
                x1 = float(bbox[0])
            else:
                area = 0.0
                x1 = 0.0
            tid = fface.get("track_id")
            tid_val = int(tid) if tid is not None else 0
            return (area, tid_val, x1)

        return sorted(swap_jobs, key=_job_key)

    @staticmethod
    def _collect_nearby_neighbor_kps5(
        current_fface: dict[str, Any],
        all_ffaces: list[dict[str, Any]],
        shift_xy: tuple[float, float] = (0.0, 0.0),
        *,
        extra_all_bboxes: Any = None,
        extra_all_kpss_5: Any = None,
    ) -> list[np.ndarray]:
        """Collect unadjusted 5-pt landmarks of any OTHER face near ``current_fface``.

        Includes unmatched/filtered-out detections supplied via ``extra_all_bboxes``
        and ``extra_all_kpss_5`` so embracing non-target partners are still protected.
        """
        cur_bbox = current_fface.get("bbox")
        if cur_bbox is None or len(cur_bbox) < 4:
            return []
        cx1, cy1, cx2, cy2 = (float(v) for v in cur_bbox[:4])
        pad = 0.5 * max(1.0, cx2 - cx1, cy2 - cy1)
        sx, sy = float(shift_xy[0]), float(shift_xy[1])

        cur_kps_raw = current_fface.get("raw_kps_5_for_neighbors")
        if cur_kps_raw is None:
            cur_kps_raw = current_fface.get("kps_5")
        cur_centroid: np.ndarray | None = None
        if cur_kps_raw is not None:
            _ck = np.asarray(cur_kps_raw, dtype=np.float32)
            if _ck.shape == (5, 2) and np.all(np.isfinite(_ck)):
                cur_centroid = _ck.mean(axis=0)

        neighbors: list[np.ndarray] = []
        collected_centroids_raw: list[np.ndarray] = []
        collected_bboxes_raw: list[tuple[float, float, float, float]] = []

        for other in all_ffaces:
            if other is current_fface:
                continue
            ob = other.get("bbox")
            if ob is None or len(ob) < 4:
                continue
            if (
                float(ob[2]) >= (cx1 - pad)
                and float(ob[0]) <= (cx2 + pad)
                and float(ob[3]) >= (cy1 - pad)
                and float(ob[1]) <= (cy2 + pad)
            ):
                nb_kps = other.get("raw_kps_5_for_neighbors")
                if nb_kps is None:
                    nb_kps = other.get("kps_5")
                if nb_kps is not None:
                    arr = np.asarray(nb_kps, dtype=np.float32).copy()
                    if arr.shape == (5, 2) and np.all(np.isfinite(arr)):
                        collected_centroids_raw.append(arr.mean(axis=0))
                        collected_bboxes_raw.append(
                            (float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3]))
                        )
                        if sx != 0.0 or sy != 0.0:
                            arr[:, 0] += sx
                            arr[:, 1] += sy
                        neighbors.append(arr)

        if (
            extra_all_bboxes is not None
            and extra_all_kpss_5 is not None
            and len(extra_all_bboxes) > 0
            and len(extra_all_kpss_5) == len(extra_all_bboxes)
        ):
            cur_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
            self_centroid_tol = max(5.0, 0.12 * max(cx2 - cx1, cy2 - cy1))
            for ob, ek in zip(extra_all_bboxes, extra_all_kpss_5):
                if ob is None or len(ob) < 4 or ek is None:
                    continue
                ox1, oy1, ox2, oy2 = (float(v) for v in ob[:4])
                if not (
                    ox2 >= (cx1 - pad)
                    and ox1 <= (cx2 + pad)
                    and oy2 >= (cy1 - pad)
                    and oy1 <= (cy2 + pad)
                ):
                    continue
                # Skip self by bbox IoU >= 0.70
                ix1, iy1 = max(cx1, ox1), max(cy1, oy1)
                ix2, iy2 = min(cx2, ox2), min(cy2, oy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                o_area = max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1)
                denom = cur_area + o_area - inter
                if denom > 0.0 and (inter / denom) >= 0.70:
                    continue
                # Skip already-collected matched/extra neighbor by bbox IoU >= 0.70
                dup_by_bbox = False
                for px1, py1, px2, py2 in collected_bboxes_raw:
                    pix1, piy1 = max(px1, ox1), max(py1, oy1)
                    pix2, piy2 = min(px2, ox2), min(py2, oy2)
                    p_inter = max(0.0, pix2 - pix1) * max(0.0, piy2 - piy1)
                    p_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)
                    p_denom = p_area + o_area - p_inter
                    if p_denom > 0.0 and (p_inter / p_denom) >= 0.70:
                        dup_by_bbox = True
                        break
                if dup_by_bbox:
                    continue
                arr = np.asarray(ek, dtype=np.float32).copy()
                if arr.shape != (5, 2) or not np.all(np.isfinite(arr)):
                    continue
                cand_c = arr.mean(axis=0)
                cand_tol = max(5.0, 0.12 * max(ox2 - ox1, oy2 - oy1))
                # Skip self or already-collected matched neighbor by scale-aware centroid proximity
                if (
                    cur_centroid is not None
                    and float(np.linalg.norm(cand_c - cur_centroid))
                    <= self_centroid_tol
                ):
                    continue
                if any(
                    float(np.linalg.norm(cand_c - prev_c)) <= cand_tol
                    for prev_c in collected_centroids_raw
                ):
                    continue
                collected_centroids_raw.append(cand_c)
                collected_bboxes_raw.append((ox1, oy1, ox2, oy2))
                if sx != 0.0 or sy != 0.0:
                    arr[:, 0] += sx
                    arr[:, 1] += sy
                neighbors.append(arr)

        return neighbors
