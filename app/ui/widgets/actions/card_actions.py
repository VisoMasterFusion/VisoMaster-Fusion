from typing import TYPE_CHECKING, Dict
import uuid

import numpy
import cv2
import torch
import gc
from torchvision.transforms import v2
from PySide6 import QtGui

import app.ui.widgets.actions.common_actions as common_widget_actions
from app.ui.widgets.actions import list_view_actions
import app.helpers.miscellaneous as misc_helpers
from app.processors.utils.faceutil import FaceAlignmentError

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


def clear_target_faces(main_window: "MainWindow", refresh_frame=True):
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "clear target faces"
    ):
        return

    # --- WEBCAM GUARD ---
    if main_window.video_processor.processing:
        if main_window.video_processor.file_type == "webcam":
            main_window.video_processor.ui_state_is_dirty = True
        else:
            main_window.video_processor.stop_processing()

    main_window.targetFacesList.clear()

    for target_face in list(main_window.target_faces.values()):
        if hasattr(target_face, "embedding_store"):
            target_face.embedding_store.clear()
        if hasattr(target_face, "assigned_input_embedding"):
            target_face.assigned_input_embedding.clear()
        if hasattr(target_face, "assigned_input_faces"):
            target_face.assigned_input_faces.clear()
        if hasattr(target_face, "assigned_merged_embeddings"):
            target_face.assigned_merged_embeddings.clear()
        if hasattr(target_face, "aged_input_embedding"):
            target_face.aged_input_embedding.clear()
        if hasattr(target_face, "assigned_kv_map"):
            target_face.assigned_kv_map = None
        if hasattr(target_face, "aged_kv_map"):
            target_face.aged_kv_map = None
        target_face.deleteLater()
    main_window.target_faces.clear()
    main_window.parameters.clear()
    if hasattr(main_window, "issue_frames_by_face"):
        main_window.issue_frames_by_face.clear()
    if hasattr(main_window, "issue_frames"):
        main_window.issue_frames.clear()
    if hasattr(main_window, "videoSeekSlider"):
        main_window.videoSeekSlider.issue_markers = set()
        main_window.videoSeekSlider.issue_markers_sorted = []
        main_window.videoSeekSlider.update()

    main_window.selected_target_face_id = None
    main_window.cur_selected_target_face_button = None
    main_window.current_kv_tensors_map = None
    # Set Parameter widget values to default
    common_widget_actions.set_widgets_values_using_face_id_parameters(
        main_window=main_window, face_id=None
    )
    video_control_actions.update_scan_review_button_states(main_window)

    # Force VRAM cleanup
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()

    # --- DIRTY FLAG : CLEAR TARGETS ---
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        main_window.video_processor.ui_state_is_dirty = True

    if refresh_frame:
        common_widget_actions.refresh_frame(main_window=main_window)


def clear_input_faces(main_window: "MainWindow"):
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "clear input faces"
    ):
        return

    main_window.inputFacesList.clear()

    for input_face in list(main_window.input_faces.values()):
        if hasattr(input_face, "embedding_store"):
            input_face.embedding_store.clear()
        if hasattr(input_face, "cropped_face"):
            input_face.cropped_face = None
        if hasattr(input_face, "kv_map"):
            input_face.kv_map = None
        input_face.deleteLater()

    main_window.input_faces.clear()

    for target_face in main_window.target_faces.values():
        target_face.assigned_input_faces = {}
        target_face.calculate_assigned_input_embedding()

    # Force VRAM cleanup
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()

    # --- DIRTY FLAG : CLEAR INPUTS ---
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        main_window.video_processor.ui_state_is_dirty = True

    common_widget_actions.refresh_frame(main_window=main_window)


def clear_merged_embeddings(main_window: "MainWindow"):
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "clear merged embeddings"
    ):
        return

    list_view_actions.stop_embedding_filter_worker(main_window)
    main_window.inputEmbeddingsList.clear()

    for embed_button in list(main_window.merged_embeddings.values()):
        if hasattr(embed_button, "embedding_store"):
            embed_button.embedding_store.clear()
        if hasattr(embed_button, "_kv_map"):
            embed_button._kv_map = None
        if hasattr(embed_button, "_kv_map_list"):
            embed_button._kv_map_list = None
        embed_button.deleteLater()

    removed_ids = set(main_window.merged_embeddings)
    main_window.merged_embeddings.clear()

    for target_face in main_window.target_faces.values():
        for eid in removed_ids:
            target_face.assigned_merged_embeddings.pop(eid, None)
        target_face.calculate_assigned_input_embedding()

    # Keep active tab state in sync
    states = getattr(main_window, "embedding_tab_states", None)
    tabs = getattr(main_window, "embeddingTabs", None)
    if states and tabs is not None:
        idx = tabs.currentIndex()
        if 0 <= idx < len(states):
            states[idx]["embeddings"] = main_window.merged_embeddings
            states[idx]["filename"] = ""
            states[idx]["list_widget"] = main_window.inputEmbeddingsList

    # Force VRAM cleanup
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()

    # --- DIRTY FLAG : CLEAR MERGED EMBEDDINGS ---
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        main_window.video_processor.ui_state_is_dirty = True

    common_widget_actions.refresh_frame(main_window=main_window)


def uncheck_all_input_faces(main_window: "MainWindow"):
    # Uncheck All other input faces
    for _, input_face_button in main_window.input_faces.items():
        input_face_button.setChecked(False)

    # Force Garbage Collection for dangling merged tensors
    gc.collect()
    # Force PyTorch to release cached VRAM back to the OS
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def uncheck_all_merged_embeddings(main_window: "MainWindow"):
    for embed_button in list_view_actions.get_all_merged_embeddings(
        main_window
    ).values():
        embed_button.setChecked(False)

    # Force Garbage Collection for dangling merged tensors
    gc.collect()
    # Force PyTorch to release cached VRAM back to the OS
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def find_target_faces(main_window: "MainWindow", clear_removed_faces: bool = False):
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(main_window, "find faces"):
        return

    # Manual "Find Faces" clears the ignore list so removed faces can be found again
    if clear_removed_faces:
        main_window._removed_target_face_embeddings = []

    control = main_window.control.copy()
    video_processor = main_window.video_processor
    if video_processor.media_path:
        frame = None
        media_capture = video_processor.media_capture

        if video_processor.file_type == "image":
            frame = misc_helpers.read_image_file(video_processor.media_path)
        elif video_processor.file_type == "video" and media_capture:
            # Stop active playback before reading from media_capture to avoid
            # racing the background decode loop on the same VideoCapture handle.
            if getattr(video_processor, "processing", False):
                video_processor.stop_processing(refresh_current_frame=False)
                media_capture = video_processor.media_capture
            if media_capture:
                # Position frame before read
                media_capture.set(
                    cv2.CAP_PROP_POS_FRAMES, video_processor.current_frame_number
                )
                # Pass rotation
                ret, frame = misc_helpers.read_frame(
                    media_capture, video_processor.media_rotation
                )
        elif video_processor.file_type == "webcam" and media_capture:
            # --- WEBCAM GUARD & THREAD SAFETY ---
            if video_processor.processing:
                # Do NOT call read_frame on cv2.VideoCapture while the Feeder Thread is running!
                if (
                    isinstance(video_processor.current_frame, numpy.ndarray)
                    and video_processor.current_frame.size > 0
                ):
                    frame = video_processor.current_frame.copy()
                else:
                    print(
                        "[WARN] Webcam is initializing. Frame not ready for extraction."
                    )
                    common_widget_actions.create_and_show_messagebox(
                        main_window,
                        "Webcam Starting",
                        "The webcam feed is currently initializing. Please wait a moment before finding faces.",
                        main_window,
                    )
                    return
            else:
                # Pass 0 for webcam rotation (Only executes if the stream is paused/idle)
                ret, frame = misc_helpers.read_frame(media_capture, 0)

        if frame is not None:
            # Frame must be in RGB format
            frame = frame[..., ::-1]  # Swap the channels from BGR to RGB

            img = torch.from_numpy(frame.astype("uint8")).to(
                main_window.models_processor.device
            )
            img = img.permute(2, 0, 1)
            if not control.get("VR180ModeEnableToggle", False) and control.get(
                "ManualRotationEnableToggle", False
            ):
                img = v2.functional.rotate(
                    img,
                    angle=control.get("ManualRotationAngleSlider", 0),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    expand=True,
                )

            faces_list: list = []
            similarity_type = str("Auto")
            recognition_model = str(
                control.get("RecognitionModelSelection", "arcface_128")
            )

            if control.get("VR180ModeEnableToggle", False):
                from app.processors.video_utils.vr_detection import (
                    detect_and_embed_vr_faces,
                )
                from app.processors.utils import platform_support

                try:
                    vr_detections = detect_and_embed_vr_faces(
                        main_window.function_worker,
                        img,
                        control,
                        extract_embeddings=True,
                        recognition_models=[recognition_model],
                        deduplicate_stereo=True,
                        similarity_type=similarity_type,
                    )
                finally:
                    platform_support.clear_all_vram_caches(
                        getattr(main_window.models_processor, "device_type", "")
                    )
                for vr_det in vr_detections:
                    face_emb = vr_det.embeddings.get(recognition_model)
                    if face_emb is None:
                        continue
                    cropped_img = vr_det.cropped_thumbnail_hwc
                    if cropped_img is None:
                        cropped_img = vr_det.cropped_face_rgb_chw.permute(
                            1, 2, 0
                        ).contiguous()
                    faces_list.append(
                        [
                            vr_det.kps_5,
                            face_emb,
                            cropped_img,
                            vr_det.cropped_face_rgb_chw,
                        ]
                    )
            else:
                _, kpss_5, _ = main_window.function_worker.run_detect(
                    img,
                    control.get("DetectorModelSelection", "retinaface_10g"),
                    max_num=control.get("MaxFacesToDetectSlider", 1),
                    score=float(control.get("DetectorScoreSlider", 50)) / 100.0,
                    input_size=(512, 512),
                    use_landmark_detection=control.get("LandmarkDetectToggle", False),
                    landmark_detect_mode=control.get(
                        "LandmarkDetectModelSelection", "2D106Det"
                    ),
                    landmark_score=float(control.get("LandmarkDetectScoreSlider", 50))
                    / 100.0,
                    from_points=control.get("DetectFromPointsToggle", False),
                    rotation_angles=[0]
                    if not control.get("AutoRotationToggle", False)
                    else [0, 90, 180, 270],
                )

                for face_kps in kpss_5:
                    try:
                        face_emb, cropped_img = main_window.function_worker.run_recognize_direct(
                            img,
                            face_kps,
                            similarity_type,
                            recognition_model,
                        )
                    except FaceAlignmentError:
                        continue
                    faces_list.append([face_kps, face_emb, cropped_img, img])

            if faces_list:
                removed_embeddings = (
                    getattr(main_window, "_removed_target_face_embeddings", []) or []
                )

                # Loop through all faces in video frame
                for face in faces_list:
                    found = False
                    # Check if this face has already been found
                    for face_id, target_face in main_window.target_faces.items():
                        parameters = main_window.parameters[target_face.face_id]
                        threshhold = parameters.get("SimilarityThresholdSlider", 60.0)
                        if main_window.function_worker.findCosineDistance(
                            target_face.get_embedding(recognition_model),
                            face[1],
                        ) >= float(threshhold):
                            found = True
                            break

                    # Skip faces the user removed until Find Faces is pressed again
                    if not found and removed_embeddings:
                        for removed_emb in removed_embeddings:
                            if (
                                main_window.function_worker.findCosineDistance(
                                    removed_emb, face[1]
                                )
                                >= 60.0
                            ):
                                found = True
                                break

                    if not found:
                        face_img = face[2].cpu().numpy()
                        face_img = face_img[
                            ..., ::-1
                        ]  # Swap the channels from RGB to BGR
                        face_img = numpy.ascontiguousarray(face_img)

                        # Make native Qimage
                        height, width, channel = face_img.shape
                        bytes_per_line = 3 * width
                        q_image = QtGui.QImage(
                            face_img.data,
                            width,
                            height,
                            bytes_per_line,
                            QtGui.QImage.Format_BGR888,
                        ).copy()

                        # Only store the embedding for the currently selected recognition model
                        embedding_store: Dict[str, numpy.ndarray] = {}
                        selected_recognition_model = control.get(
                            "RecognitionModelSelection", "arcface_128"
                        )

                        # The embedding for the selected model was already calculated
                        embedding_store[str(selected_recognition_model)] = face[1]

                        face_id = str(uuid.uuid1())

                        # Pass QImage instead of Pixmap
                        list_view_actions.add_media_thumbnail_to_target_faces_list(
                            main_window, face_img, embedding_store, q_image, face_id
                        )

                        if control.get("KeepInputToggle", False) or control.get(
                            "AutoSwapToggle", False
                        ):
                            new_target_face = main_window.target_faces.get(face_id)
                            if new_target_face:
                                # Assign checked Input Faces
                                for (
                                    input_face_id,
                                    input_face_button,
                                ) in main_window.input_faces.items():
                                    if input_face_button.isChecked():
                                        new_target_face.assigned_input_faces[
                                            input_face_id
                                        ] = input_face_button.embedding_store

                                # Assign checked Embeddings
                                for (
                                    embed_id,
                                    embed_button,
                                ) in list_view_actions.get_all_merged_embeddings(
                                    main_window
                                ).items():
                                    if embed_button.isChecked():
                                        new_target_face.assigned_merged_embeddings[
                                            embed_id
                                        ] = embed_button.embedding_store

                                # Recalculate assigned embeddings
                                new_target_face.calculate_assigned_input_embedding()

            # Select the first target face if no target face is already selected
            if main_window.target_faces and not main_window.selected_target_face_id:
                list(main_window.target_faces.values())[0].click()

    # --- WEBCAM GUARD ---
    if main_window.video_processor.processing:
        if main_window.video_processor.file_type == "webcam":
            main_window.video_processor.ui_state_is_dirty = True
        else:
            main_window.video_processor.stop_processing()

    common_widget_actions.refresh_frame(main_window)
    video_control_actions.update_scan_review_button_states(main_window)

    common_widget_actions.update_gpu_memory_progressbar(main_window)
