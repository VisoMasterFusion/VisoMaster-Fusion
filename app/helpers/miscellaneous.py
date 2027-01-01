import copy
import math
import os
import re
import shutil
import cv2
import time
from bisect import bisect_left, bisect_right
from collections import UserDict, OrderedDict
from dataclasses import dataclass
import hashlib
import numpy as np
from functools import wraps
from datetime import datetime
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Collection,
    Dict,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
import threading
import subprocess
import json

import torch
from PIL import Image, PngImagePlugin

from app.helpers.landmark_lines import LANDMARK_LINES, paint_landmark_lines

if TYPE_CHECKING:
    from skimage import transform as trans

# --- Global Scope ---

# Scaling transforms cache — bounded LRU so long sessions with many interpolation
# setting changes cannot grow this indefinitely.  In practice 2–5 entries are used.
_transform_cache: OrderedDict = OrderedDict()
_transform_cache_lock = threading.Lock()
_TRANSFORM_CACHE_MAX = 32
image_extensions = (
    ".jpg",
    ".jpeg",
    ".jpe",
    ".png",
    ".webp",
    ".tif",
    ".tiff",
    ".jp2",
    ".exr",
    ".hdr",
    ".ras",
    ".pnm",
    ".ppm",
    ".pgm",
    ".pbm",
    ".pfm",
)
video_extensions = (
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".wmv",
    ".flv",
    ".webm",
    ".m4v",
    ".3gp",
    ".gif",
    ".ts",
)

# High-resolution thumbnail bounds (16:9 widescreen master with high-DPI headroom)
DEFAULT_THUMB_MAX_WIDTH: int = 320
DEFAULT_THUMB_MAX_HEIGHT: int = 180

# --- Class Definitions ---


class ThumbnailManager:
    """
    Manages the creation, storage, and retrieval of media file thumbnails.

    This class encapsulates all thumbnail-related logic, such as hashing filenames,
    managing the thumbnail storage directory, and generating thumbnail images from
    video frames or images.
    """

    _METADATA_KEY = "VisoMasterMediaMetadata"
    _METADATA_SCHEMA_VERSION = 3
    _JPEG_USER_COMMENT_TAG = 0x9286
    _JPEG_USER_COMMENT_PREFIX = b"ASCII\x00\x00\x00"

    def __init__(
        self,
        thumbnail_dir: str | Path = ".thumbnails",
        max_width: int = DEFAULT_THUMB_MAX_WIDTH,
        max_height: int = DEFAULT_THUMB_MAX_HEIGHT,
    ):
        """
        Initializes the ThumbnailManager.

        Args:
            thumbnail_dir (str | Path): The directory to store thumbnails.
            max_width (int): Maximum cached thumbnail width in pixels.
            max_height (int): Maximum cached thumbnail height in pixels.
        """
        self.thumbnail_dir = os.path.abspath(
            os.path.join(os.getcwd(), str(thumbnail_dir))
        )
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self._lock = threading.Lock()
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        """
        Ensures that the thumbnail storage directory exists.
        This is a private method called during initialization.
        """
        os.makedirs(self.thumbnail_dir, exist_ok=True)

    def _get_file_hash(self, file_path: str, source_stat=None) -> str:
        """
        Generates a unique hash for a file based on its name and size.

        Args:
            file_path (str): The absolute path to the file.

        Returns:
            str: A unique MD5 hash string for the file.
        """
        name = os.path.basename(file_path)
        file_size = (
            source_stat.st_size
            if source_stat is not None
            else os.path.getsize(file_path)
        )
        hash_input = f"{name}_{file_size}"
        return hashlib.md5(hash_input.encode("utf-8")).hexdigest()

    def get_thumbnail_path(
        self, file_path: str, *, source_stat=None
    ) -> Tuple[str, str]:
        """
        Generates the potential paths for a thumbnail (PNG and JPG).

        Args:
            file_path (str): The path to the original media file.

        Returns:
            tuple[str, str]: A tuple containing the ideal PNG path and the fallback JPG path.
        """
        file_hash = self._get_file_hash(file_path, source_stat)
        png_path = os.path.join(self.thumbnail_dir, f"{file_hash}.png")
        jpg_path = os.path.join(self.thumbnail_dir, f"{file_hash}.jpg")
        return png_path, jpg_path

    def find_existing_thumbnail(
        self, file_path: str, *, source_stat=None
    ) -> str | None:
        """
        Checks for an existing thumbnail file (PNG or JPG) and returns its path.

        Args:
            file_path (str): The path to the original media file.

        Returns:
            str | None: The path to the existing thumbnail, or None if it doesn't exist.
        """
        png_path, jpg_path = self.get_thumbnail_path(file_path, source_stat=source_stat)
        with self._lock:
            if os.path.exists(png_path):
                return png_path
            if os.path.exists(jpg_path):
                return jpg_path
        return None

    def _build_metadata_payload(
        self, file_path: str, metadata, source_stat=None
    ) -> str | None:
        if metadata is None:
            return None

        try:
            stat = source_stat if source_stat is not None else os.stat(file_path)
        except OSError:
            return None

        payload = {
            "version": self._METADATA_SCHEMA_VERSION,
            "source_size": int(stat.st_size),
            "source_mtime_ns": int(stat.st_mtime_ns),
            "media": {
                "width": int(metadata.width),
                "height": int(metadata.height),
                "total_frames": int(metadata.total_frames),
                "frame_rate": float(metadata.frame_rate),
                "bitrate_kbits": float(metadata.bitrate_kbits),
            },
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)

    def _metadata_payload_is_current(
        self, payload: dict, file_path: str, source_stat=None
    ) -> bool:
        try:
            stat = source_stat if source_stat is not None else os.stat(file_path)
        except OSError:
            return False

        return (
            int(payload.get("version", -1)) == self._METADATA_SCHEMA_VERSION
            and int(payload.get("source_size", -1)) == int(stat.st_size)
            and int(payload.get("source_mtime_ns", -1)) == int(stat.st_mtime_ns)
        )

    def _metadata_from_payload(self, payload: dict, file_path: str, source_stat=None):
        if not self._metadata_payload_is_current(payload, file_path, source_stat):
            return None

        media = payload.get("media", {})
        try:
            return MediaMetadata(
                width=max(0, int(media.get("width", 0))),
                height=max(0, int(media.get("height", 0))),
                total_frames=max(0, int(media.get("total_frames", 0))),
                frame_rate=max(0.0, float(media.get("frame_rate", 0.0))),
                bitrate_kbits=max(0.0, float(media.get("bitrate_kbits", 0.0))),
            )
        except (TypeError, ValueError):
            return None

    def get_thumbnail_metadata(
        self, thumbnail_path: str, file_path: str, *, source_stat=None
    ):
        """Read cached media metadata embedded in a thumbnail image."""
        try:
            with self._lock:
                with Image.open(thumbnail_path) as image:
                    if image.format == "PNG":
                        raw_payload = image.info.get(self._METADATA_KEY)
                    elif image.format == "JPEG":
                        raw_payload = image.getexif().get(self._JPEG_USER_COMMENT_TAG)
                    else:
                        raw_payload = None
        except Exception:
            return None

        if isinstance(raw_payload, bytes):
            if raw_payload.startswith(self._JPEG_USER_COMMENT_PREFIX):
                raw_payload = raw_payload[len(self._JPEG_USER_COMMENT_PREFIX) :]
            try:
                raw_payload = raw_payload.decode("ascii")
            except UnicodeDecodeError:
                return None
        if not isinstance(raw_payload, str):
            return None

        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError:
            return None
        return self._metadata_from_payload(payload, file_path, source_stat)

    def create_thumbnail(
        self,
        frame: np.ndarray,
        file_path: str | Path,
        metadata=None,
        *,
        source_stat=None,
    ) -> Optional[str]:
        """
        Saves a given frame as an optimized thumbnail image.

        It tries to save as a high-quality PNG. If the PNG is too large,
        it falls back to an optimized JPEG.

        Args:
            frame (np.ndarray): The image frame (from OpenCV) to save.
            file_path (str | Path): The path of the *original media file* to generate the thumbnail name.

        Returns:
            Optional[str]: The written thumbnail file path.
        """
        file_str = str(file_path)
        png_path, jpg_path = self.get_thumbnail_path(file_str, source_stat=source_stat)

        # Color format conversion to avoid errors
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

        height, width, _ = frame.shape
        width, height = get_scaled_resolution(
            media_width=width,
            media_height=height,
            max_height=self.max_height,
            max_width=self.max_width,
        )

        width, height = max(1, width), max(1, height)
        resized_frame = cv2.resize(
            frame, (width, height), interpolation=cv2.INTER_LANCZOS4
        )

        metadata_payload = self._build_metadata_payload(file_str, metadata, source_stat)
        max_png_bytes = 80 * 1024

        if not metadata_payload:
            try:
                ok, encoded = cv2.imencode(".png", resized_frame)
                if not ok:
                    raise RuntimeError("Failed to encode PNG thumbnail.")
                png_bytes = encoded.tobytes()
                if len(png_bytes) > max_png_bytes:
                    raise Exception("PNG file too large, falling back to JPEG.")
                # Write and stale-sibling cleanup are one atomic transaction
                # under self._lock; using cv2.imencode + open(..., "wb") also
                # supports non-ASCII Windows paths where cv2.imwrite fails.
                with self._lock:
                    with open(png_path, "wb") as f:
                        f.write(png_bytes)
                    if os.path.exists(jpg_path):
                        os.remove(jpg_path)
                return png_path
            except Exception:
                jpeg_params = [
                    cv2.IMWRITE_JPEG_QUALITY,
                    95,
                    cv2.IMWRITE_JPEG_OPTIMIZE,
                    1,
                    cv2.IMWRITE_JPEG_PROGRESSIVE,
                    1,
                ]
                ok, encoded = cv2.imencode(".jpg", resized_frame, jpeg_params)
                if not ok:
                    raise RuntimeError("Failed to encode JPEG thumbnail.")
                jpg_bytes = encoded.tobytes()
                with self._lock:
                    with open(jpg_path, "wb") as f:
                        f.write(jpg_bytes)
                    if os.path.exists(png_path):
                        os.remove(png_path)
                return jpg_path

        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)

        try:
            pnginfo = PngImagePlugin.PngInfo()
            pnginfo.add_text(self._METADATA_KEY, metadata_payload)
            # Same atomic transaction as the metadata-less path above: save,
            # size verdict and cleanup must not be observable half-done.
            with self._lock:
                image.save(png_path, format="PNG", optimize=True, pnginfo=pnginfo)
                if os.path.getsize(png_path) > max_png_bytes:
                    os.remove(png_path)
                    raise Exception("PNG file too large, falling back to JPEG.")
                if os.path.exists(jpg_path):
                    os.remove(jpg_path)
            return png_path
        except Exception:
            exif = Image.Exif()
            exif[self._JPEG_USER_COMMENT_TAG] = (
                self._JPEG_USER_COMMENT_PREFIX + metadata_payload.encode("ascii")
            )
            exif_bytes = exif.tobytes()
            with self._lock:
                image.save(
                    jpg_path,
                    format="JPEG",
                    quality=95,
                    optimize=True,
                    progressive=True,
                    exif=exif_bytes,
                )
                if os.path.exists(png_path):
                    os.remove(png_path)
            return jpg_path

    def ensure_thumbnail_and_metadata(
        self, file_path: str | Path
    ) -> Tuple[Optional[str], Optional["MediaMetadata"]]:
        """Fast-path: return cached thumbnail + embedded metadata, or generate both."""
        file_str = str(file_path)
        file_type = get_file_type(file_str)
        if not file_type:
            return None, None

        existing_thumb = self.find_existing_thumbnail(file_str)
        if existing_thumb:
            cached_meta = self.get_thumbnail_metadata(existing_thumb, file_str)
            if cached_meta is not None:
                return existing_thumb, cached_meta

        metadata = probe_media_metadata(file_str, file_type)
        frame: Optional[np.ndarray] = None
        if file_type == "image":
            frame = read_image_file(file_str)
        elif file_type == "video":
            cap = cv2.VideoCapture(file_str)
            try:
                if cap.isOpened():
                    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                    total_frames = (
                        metadata.total_frames
                        if (metadata is not None and metadata.total_frames > 0)
                        else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    )
                    target_frame = max(0, total_frames // 2) if total_frames > 1 else 0
                    rotation_angle = get_video_rotation(file_str)
                    if target_frame > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_frame))
                        ret, decoded = read_frame(cap, rotation_angle)
                        if ret and decoded is not None:
                            frame = decoded
                    if frame is None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                        ret, decoded = read_frame(cap, rotation_angle)
                        if ret and decoded is not None:
                            frame = decoded
            finally:
                release_capture(cap)

        if frame is not None:
            thumb_path = self.create_thumbnail(frame, file_str, metadata=metadata)
            return thumb_path, metadata

        return existing_thumb, metadata


def read_onnx_input_names(path: str) -> set[str] | None:
    """Names of the inputs of an ONNX model, without reading its weights.

    None if the file cannot be read this way. Fast even with a model of several GB.
    """

    def number(file) -> int:
        value = shift = 0
        while byte := file.read(1):
            value |= (byte[0] & 0x7F) << shift
            if byte[0] < 0x80:
                return value
            shift += 7
        raise EOFError

    def fields(file, end: int):
        """Number and size of each field; the caller may read it or not."""
        while file.tell() < end:
            key = number(file)
            kind = key & 7
            if kind == 0:
                number(file)
                continue
            size = {1: 8, 5: 4}.get(kind) or number(file)
            after = file.tell() + size
            if kind not in (1, 2, 5) or after > end:
                raise ValueError("not an ONNX file")
            yield key >> 3, size
            file.seek(after)

    names = set()
    try:
        with open(path, "rb") as file:
            for field, size in fields(file, os.path.getsize(path)):
                if field != 7:  # ModelProto.graph
                    continue
                for part, part_size in fields(file, file.tell() + size):
                    if part != 11:  # GraphProto.input
                        continue
                    for item, length in fields(file, file.tell() + part_size):
                        if item == 1:  # ValueInfoProto.name
                            name = file.read(length).decode("utf-8")
                            names.add(name.split(":")[0])
    except (OSError, EOFError, ValueError):
        return None
    return names or None


class DFMModelManager:
    """
    Manages the discovery and retrieval of DeepFace Model (DFM) files.

    This class scans a specified directory for .dfm and .onnx model files,
    making them available for use in the application, for example, in UI dropdowns.
    """

    def __init__(self, models_path: str = "./model_assets/dfm_models"):
        """
        Initializes the DFMModelManager.

        Args:
            models_path (str): The path to the directory containing DFM model files.
        """
        self.models_path = models_path
        self.models_data: Dict[str, str] = {}
        self._inputs: Dict[str, set[str] | None] = {}
        self.refresh_models()

    def refresh_models(self) -> None:
        """
        Scans the model directory and updates the internal dictionary of found models.
        """
        self.models_data.clear()
        self._inputs.clear()
        if not os.path.isdir(self.models_path):
            print(f"[WARN] DFM models directory not found at: {self.models_path}")
            return

        # A model with its weights in files of their own is a folder.
        folders = sorted(
            entry.path for entry in os.scandir(self.models_path) if entry.is_dir()
        )
        for folder in (self.models_path, *folders):
            for dfm_file in os.listdir(folder):
                if dfm_file.lower().endswith((".dfm", ".onnx")):
                    path = os.path.join(folder, dfm_file)
                    name = dfm_file
                    if name in self.models_data:
                        name = f"{os.path.basename(folder)}/{dfm_file}"
                    self.models_data[name] = path

    def get_models_data(self) -> dict:
        """Returns the dictionary mapping model filenames to their full paths."""
        return self.models_data

    def model_has_input(self, model: str, name: str) -> bool:
        """Whether a model has an input, such as "morph_value". True if unknown."""
        if model not in self._inputs:
            path = self.models_data.get(model)
            self._inputs[model] = read_onnx_input_names(path) if path else None
        inputs = self._inputs[model]
        return inputs is None or name in inputs

    def get_selection_values(self) -> list:
        """Returns a list of model filenames for use in selection widgets."""
        return list(self.models_data.keys())

    def get_default_value(self) -> str:
        """Returns the filename of the first model found, or an empty string."""
        dfm_values = self.get_selection_values()
        return dfm_values[0] if dfm_values else ""


# Datatype used for storing parameter values
# Major use case for subclassing this is to fallback to a default value, when trying to access value from a non-existing key
# Helps when saving/importing workspace or parameters from external file after a future update including new Parameter widgets
class ParametersDict(UserDict):
    def __init__(self, parameters, default_parameters: dict):
        super().__init__(parameters)
        self._default_parameters = default_parameters

    def __getitem__(self, key):
        if key in self.data:
            return self.data[key]
        val = self._default_parameters[key]
        if isinstance(val, (int, float, str, bool, bytes, type(None))):
            return val
        return copy.deepcopy(val)

    def copy(self):
        new_data = {
            k: v
            if isinstance(v, (int, float, str, bool, bytes, type(None)))
            else copy.deepcopy(v)
            for k, v in self.data.items()
        }
        return ParametersDict(new_data, self._default_parameters)

    def __copy__(self):
        return self.copy()

    def get(self, key, default=None):
        # Python 3.12 added UserDict.get(), which short-circuits on
        # `key in self` and therefore never reaches our default-parameter
        # fallback in __getitem__. Route through __getitem__ again so a key
        # that only exists in _default_parameters still resolves to its
        # default instead of the caller's fallback.
        try:
            return self[key]
        except KeyError:
            return default


def copy_mapping_data(value: object) -> dict[str, Any]:
    """Return a plain dict copy when *value* is any mapping-like object.

    This preserves `ParametersDict` and other `Mapping` subclasses while keeping
    non-mapping inputs on a safe empty-dict fallback.
    """
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def is_detected_face_eligible_for_matching(
    kps: np.ndarray | None,
    bbox: np.ndarray | None,
    min_face_pixels: int,
) -> bool:
    """Return True when a detected face is valid enough for matching.

    This mirrors the standard frame-worker gate used before recognition and
    matching: keypoints must exist and be finite, and the shortest bbox side
    must meet the minimum face-size threshold.
    """
    if kps is None or kps.size == 0:
        return False
    if np.any(np.isnan(kps)) or np.any(np.isinf(kps)):
        return False
    if bbox is None or bbox.size < 4:
        return False

    shortest_side = min(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]))
    return shortest_side >= float(min_face_pixels)


BBOX_ONLY_DETECTOR_MODES: frozenset[str] = frozenset({"Yolov11 VR180", "Yolov12 VR180"})

# Input/source face loading (workspace load, folder import, Face Sets, Job Manager,
# lazy input-face alignment, re-aging, and iris reference alignment) runs once per
# source photo rather than per video frame. Always using RetinaFace guarantees
# accurate 5-point ArcFace/FFHQ alignment, 90/180/270-deg auto-rotation, and the
# close-up padding fallback regardless of which video detector is selected
# (SCRFD, Yolov8, Yunet, Yolov11 VR180, or Yolov12 VR180).
INPUT_FACE_DETECTOR_MODE: str = "RetinaFace"


def resolve_kps5_detector_mode(
    control: Mapping[str, Any] | None,
    *,
    bbox_only_fallback: str | None = "RetinaFace",
) -> str | None:
    """Return a 5-point landmark detector mode matching the active detector.

    Reuses ``DetectorModelSelection`` for native 5-point detectors (RetinaFace,
    SCRFD, Yolov8, Yunet) so auxiliary landmark re-detection does not evict and
    reload the active frame detector on every frame. Bbox-only VR180 detectors
    do not emit real 5-point keypoints when ``use_landmark_detection=False``, so
    they return ``bbox_only_fallback`` (or ``None`` when callers prefer keeping
    existing landmarks).
    """
    if not isinstance(control, Mapping):
        return "RetinaFace"
    raw_mode = control.get("DetectorModelSelection", "RetinaFace")
    if not isinstance(raw_mode, str):
        return "RetinaFace"
    detect_mode = raw_mode.strip()
    if not detect_mode:
        return "RetinaFace"
    if detect_mode in BBOX_ONLY_DETECTOR_MODES:
        return bbox_only_fallback
    return detect_mode


def resolve_detector_input_size(
    control: Mapping[str, Any] | None,
    detect_mode: str,
) -> tuple[int, int]:
    """Return the configured square input size for RetinaFace/SCRFD detectors.

    Defaults to (512, 512) to preserve existing TensorRT caches unless the user
    explicitly selects 640 in ``DetectorInputSizeSelection``.
    """
    if detect_mode in ("RetinaFace", "SCRFD"):
        raw_size = str((control or {}).get("DetectorInputSizeSelection", "512")).strip()
        if raw_size == "640":
            return (640, 640)
    return (512, 512)


def _extract_target_embedding_and_id(
    target_id: object,
    target_face: Any,
    recognition_model: str,
) -> tuple[str, np.ndarray | None]:
    """Extract string face_id and ArcFace embedding from a TargetFace or snapshot dict."""
    if isinstance(target_face, Mapping):
        face_id_str = str(target_face.get("face_id", target_id))
        embs_by_model = target_face.get("embeddings_by_model") or {}
        model_embs = (
            embs_by_model.get(recognition_model)
            if isinstance(embs_by_model, Mapping)
            else None
        )
        if isinstance(model_embs, Mapping):
            target_embedding = model_embs.get("Auto")
            if target_embedding is None and model_embs:
                target_embedding = next(iter(model_embs.values()))
        else:
            target_embedding = model_embs
    else:
        face_id_str = str(getattr(target_face, "face_id", target_id))
        get_emb = getattr(target_face, "get_embedding", None)
        target_embedding = get_emb(recognition_model) if callable(get_emb) else None

    if not isinstance(target_embedding, np.ndarray) or target_embedding.size == 0:
        return face_id_str, None
    return face_id_str, target_embedding


def find_best_target_match(
    detected_embedding: np.ndarray,
    function_worker: Any,
    target_faces: Mapping[object, Any],
    face_parameters: Mapping[str, object],
    default_params: Mapping[str, Any],
    recognition_model: str,
) -> tuple[Any | None, ParametersDict | None, float]:
    """Return the best matching target face for a detected embedding.

    The caller supplies the current face-parameter mapping and default params so
    this helper can apply the same per-face threshold logic everywhere it is
    used, including playback/render and issue scans.
    """
    best_target = None
    best_params_pd = None
    highest_sim = -1.0
    default_params_dict = dict(default_params)

    for target_id, target_face in target_faces.items():
        face_id_str, target_embedding = _extract_target_embedding_and_id(
            target_id, target_face, recognition_model
        )
        face_specific_params = copy_mapping_data(face_parameters.get(face_id_str))
        current_params_pd = ParametersDict(face_specific_params, default_params_dict)
        if target_embedding is None:
            continue

        sim = function_worker.findCosineDistance(detected_embedding, target_embedding)
        if sim >= current_params_pd["SimilarityThresholdSlider"] and sim > highest_sim:
            highest_sim = sim
            best_target = target_face
            best_params_pd = current_params_pd

    return best_target, best_params_pd, highest_sim


def assign_faces_to_targets(
    detected_embeddings: Sequence[np.ndarray | None],
    function_worker: Any,
    target_faces: Mapping[object, Any],
    face_parameters: Mapping[str, object],
    default_params: Mapping[str, Any],
    recognition_model: str,
    only_best_match: bool = False,
    preferred_target_ids: Sequence[str | None] | None = None,
    track_continuity_bonus: float = 5.0,
    rescued_target_ids: Sequence[str | None] | None = None,
) -> list[tuple[Any | None, ParametersDict | None, float]]:
    """Assign detected faces to target faces using optimal 1-to-1 Hungarian matching.

    Solves maximum-weight bipartite assignment over ``(N_faces x M_targets)`` so
    two people in an embrace never duplicate one target onto both faces or drop
    the second target.

    - ``preferred_target_ids``: optional per-face previously locked target_id
      that receives ``+track_continuity_bonus`` to prevent frame-to-frame flips.
    - ``rescued_target_ids``: optional per-face rescued target_id. Only that
      specific target may bypass ``SimilarityThresholdSlider`` for that face;
      other targets keep their strict thresholds.
    - When ``only_best_match=False``, after locking optimal 1-to-1 assignments,
      any remaining unassigned face that still meets a target's threshold gets
      its highest-scoring eligible target (preserving multi-face single-target).
    """
    num_faces = len(detected_embeddings)
    if num_faces == 0:
        return []

    default_params_dict = dict(default_params)
    target_entries: list[tuple[str, Any, ParametersDict, np.ndarray]] = []
    for target_id, target_face in target_faces.items():
        face_id_str, target_embedding = _extract_target_embedding_and_id(
            target_id, target_face, recognition_model
        )
        if target_embedding is None:
            continue
        face_specific_params = copy_mapping_data(face_parameters.get(face_id_str))
        params_pd = ParametersDict(face_specific_params, default_params_dict)
        target_entries.append((face_id_str, target_face, params_pd, target_embedding))

    num_targets = len(target_entries)
    if num_targets == 0:
        return [(None, None, -1.0) for _ in range(num_faces)]

    similarity_matrix = np.full((num_faces, num_targets), -1.0, dtype=np.float64)
    eligible_matrix = np.zeros((num_faces, num_targets), dtype=bool)
    effective_score_matrix = np.full((num_faces, num_targets), -1.0, dtype=np.float64)

    for face_idx, det_emb in enumerate(detected_embeddings):
        if not isinstance(det_emb, np.ndarray) or det_emb.size == 0:
            continue
        pref_tid = (
            str(preferred_target_ids[face_idx])
            if (
                preferred_target_ids is not None
                and face_idx < len(preferred_target_ids)
                and preferred_target_ids[face_idx] is not None
            )
            else None
        )
        rescued_tid = (
            str(rescued_target_ids[face_idx])
            if (
                rescued_target_ids is not None
                and face_idx < len(rescued_target_ids)
                and rescued_target_ids[face_idx] is not None
            )
            else None
        )
        for tgt_idx, (tgt_id_str, _tgt_face, tgt_params, tgt_emb) in enumerate(
            target_entries
        ):
            sim = float(function_worker.findCosineDistance(det_emb, tgt_emb))
            similarity_matrix[face_idx, tgt_idx] = sim
            threshold = float(tgt_params["SimilarityThresholdSlider"])
            is_rescued_pair = rescued_tid is not None and tgt_id_str == rescued_tid
            if sim >= threshold or is_rescued_pair:
                eligible_matrix[face_idx, tgt_idx] = True
                bonus = (
                    float(track_continuity_bonus)
                    if (pref_tid is not None and tgt_id_str == pref_tid)
                    else 0.0
                )
                effective_score_matrix[face_idx, tgt_idx] = sim + bonus

    assignments: list[tuple[Any | None, ParametersDict | None, float]] = [
        (None, None, -1.0) for _ in range(num_faces)
    ]

    from scipy.optimize import linear_sum_assignment

    invalid_cost = 1e6
    cost_matrix = np.where(eligible_matrix, -effective_score_matrix, invalid_cost)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    for face_idx, tgt_idx in zip(row_ind, col_ind):
        if eligible_matrix[face_idx, tgt_idx]:
            _tid_str, tgt_face, tgt_params, _tgt_emb = target_entries[tgt_idx]
            assignments[int(face_idx)] = (
                tgt_face,
                tgt_params,
                float(similarity_matrix[face_idx, tgt_idx]),
            )

    if not only_best_match:
        for face_idx in range(num_faces):
            if assignments[face_idx][0] is not None:
                continue
            best_tgt_idx = -1
            best_eff_score = -float("inf")
            for tgt_idx in range(num_targets):
                if (
                    eligible_matrix[face_idx, tgt_idx]
                    and effective_score_matrix[face_idx, tgt_idx] > best_eff_score
                ):
                    best_eff_score = float(effective_score_matrix[face_idx, tgt_idx])
                    best_tgt_idx = tgt_idx
            if best_tgt_idx != -1:
                _tid_str, tgt_face, tgt_params, _tgt_emb = target_entries[best_tgt_idx]
                assignments[face_idx] = (
                    tgt_face,
                    tgt_params,
                    float(similarity_matrix[face_idx, best_tgt_idx]),
                )

    return assignments


def count_issue_scan_frames(
    scan_ranges: Sequence[tuple[int, int]],
    dropped_frames: Collection[int],
) -> int:
    """Count scan frames after excluding dropped render frames.

    This keeps issue-scan progress and summary stats aligned with the frames that
    render/output will actually keep.
    """
    normalized_ranges = normalize_issue_scan_ranges(scan_ranges)
    normalized_dropped = sorted({int(frame) for frame in dropped_frames})
    total_frames = 0

    for start_frame, end_frame in normalized_ranges:
        normalized_start = int(start_frame)
        normalized_end = int(end_frame)
        if normalized_end < normalized_start:
            continue

        dropped_in_range = bisect_right(
            normalized_dropped, normalized_end
        ) - bisect_left(normalized_dropped, normalized_start)
        total_frames += (normalized_end - normalized_start + 1) - dropped_in_range

    return total_frames


def normalize_issue_scan_ranges(
    scan_ranges: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return chronologically sorted, overlap-merged scan ranges."""
    normalized: list[tuple[int, int]] = []

    for start_frame, end_frame in scan_ranges:
        normalized_start = int(start_frame)
        normalized_end = int(end_frame)
        if normalized_end < normalized_start:
            continue
        normalized.append((normalized_start, normalized_end))

    if not normalized:
        return []

    normalized.sort()
    merged_ranges: list[tuple[int, int]] = [normalized[0]]

    for start_frame, end_frame in normalized[1:]:
        previous_start, previous_end = merged_ranges[-1]
        if start_frame <= previous_end:
            merged_ranges[-1] = (previous_start, max(previous_end, end_frame))
        else:
            merged_ranges.append((start_frame, end_frame))

    return merged_ranges


# --- Function Definitions ---


def get_scaling_transforms(control_params: dict) -> tuple:
    """
    Creates and caches a set of image scaling transformations based on control parameters.

    This function acts as a performance optimization. Creating transform objects can be
    resource-intensive. This function generates a unique key based on the current
    interpolation settings, checks if the transforms for these settings already exist
    in a cache (`_transform_cache`), and returns them if so. Otherwise, it creates
    the new set of transforms, caches them, and then returns them.

    Args:
        control_params (dict): A dictionary containing user-configurable settings,
                               including various interpolation mode selections.

    Returns:
        tuple: A large tuple containing various configured `torchvision.transforms.v2.Resize`
               objects and interpolation mode enums for different parts of the image
               processing pipeline.
    """
    raw_antialias = control_params.get("AntialiasTypeSelection", "True")
    antialias_method = (
        raw_antialias
        if isinstance(raw_antialias, bool)
        else str(raw_antialias).strip().lower() == "true"
    )

    # A unique key is created from all relevant control parameters.
    # This key represents a specific combination of user settings.
    config_key = (
        control_params.get("get_cropped_face_kpsTypeSelection", "BILINEAR"),
        control_params.get("original_face_128_384TypeSelection", "BILINEAR"),
        control_params.get("original_face_512TypeSelection", "BILINEAR"),
        control_params.get("UntransformTypeSelection", "BILINEAR"),
        control_params.get("ScalebackFrameTypeSelection", "BILINEAR"),
        control_params.get("expression_faceeditor_t256TypeSelection", "BILINEAR"),
        control_params.get("expression_faceeditor_backTypeSelection", "BILINEAR"),
        control_params.get("block_shiftTypeSelection", "NEAREST"),
        antialias_method,
    )

    # Performance check: If this exact configuration is already in the cache, return it immediately.
    with _transform_cache_lock:
        if config_key in _transform_cache:
            _transform_cache.move_to_end(config_key)  # refresh LRU position
            return _transform_cache[config_key]

    # --- If not cached, create the new set of transforms ---
    from torchvision.transforms import v2

    # Map user-friendly string names to the actual PyTorch interpolation objects.
    interpolation_map = {
        "NEAREST": v2.InterpolationMode.NEAREST,
        "BILINEAR": v2.InterpolationMode.BILINEAR,
        "BICUBIC": v2.InterpolationMode.BICUBIC,
    }
    interpolation_get_cropped_face_kps = interpolation_map.get(
        control_params.get("get_cropped_face_kpsTypeSelection", "BILINEAR"),
        v2.InterpolationMode.BILINEAR,
    )
    interpolation_original_face_128_384 = interpolation_map.get(
        control_params.get("original_face_128_384TypeSelection", "BILINEAR"),
        v2.InterpolationMode.BILINEAR,
    )
    interpolation_original_face_512 = interpolation_map.get(
        control_params.get("original_face_512TypeSelection", "BILINEAR"),
        v2.InterpolationMode.BILINEAR,
    )
    interpolation_Untransform = interpolation_map.get(
        control_params.get("UntransformTypeSelection", "BILINEAR"),
        v2.InterpolationMode.BILINEAR,
    )
    interpolation_scaleback = interpolation_map.get(
        control_params.get("ScalebackFrameTypeSelection", "BILINEAR"),
        v2.InterpolationMode.BILINEAR,
    )
    interpolation_expression_faceeditor_t256 = interpolation_map.get(
        control_params.get("expression_faceeditor_t256TypeSelection", "BILINEAR"),
        v2.InterpolationMode.BILINEAR,
    )
    interpolation_expression_faceeditor_back = interpolation_map.get(
        control_params.get("expression_faceeditor_backTypeSelection", "BILINEAR"),
        v2.InterpolationMode.BILINEAR,
    )

    interpolation_block_shift_map = {
        "NEAREST": "nearest",
        "BILINEAR": "bilinear",
        "BICUBIC": "bicubic",
    }
    interpolation_block_shift = interpolation_block_shift_map.get(
        control_params.get("block_shiftTypeSelection", "NEAREST"),
        "nearest",
    )

    # Create the specific Resize transform objects with the selected settings.
    t256_face = v2.Resize(
        (256, 256),
        interpolation=interpolation_expression_faceeditor_t256,
        antialias=antialias_method,
    )
    t512 = v2.Resize(
        (512, 512),
        interpolation=interpolation_original_face_512,
        antialias=antialias_method,
    )
    t384 = v2.Resize(
        (384, 384),
        interpolation=interpolation_original_face_128_384,
        antialias=antialias_method,
    )
    t256 = v2.Resize(
        (256, 256),
        interpolation=interpolation_original_face_128_384,
        antialias=antialias_method,
    )
    t128 = v2.Resize(
        (128, 128),
        interpolation=interpolation_original_face_128_384,
        antialias=antialias_method,
    )

    # Store the entire collection of new transforms in a tuple.
    result = (
        t512,
        t384,
        t256,
        t128,
        interpolation_get_cropped_face_kps,
        interpolation_original_face_128_384,
        interpolation_original_face_512,
        interpolation_Untransform,
        interpolation_scaleback,
        t256_face,
        interpolation_expression_faceeditor_back,
        interpolation_block_shift,
    )

    # Save the result in the cache before returning it.
    # Evict the oldest entry first if the cache is at capacity (LRU).
    with _transform_cache_lock:
        if len(_transform_cache) >= _TRANSFORM_CACHE_MAX:
            _transform_cache.popitem(last=False)
        _transform_cache[config_key] = result

    return result


def absoluteFilePaths(directory: str, include_subfolders=False):
    if include_subfolders:
        for dirpath, _, filenames in os.walk(directory):
            for f in filenames:
                yield os.path.abspath(os.path.join(dirpath, f))
    else:
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if os.path.isfile(file_path):
                yield file_path


def truncate_text(text):
    if len(text) >= 35:
        return f"{text[:32]}..."
    return text


def get_video_files(folder_name, include_subfolders=False):
    return [
        f
        for f in absoluteFilePaths(folder_name, include_subfolders)
        if f.lower().endswith(video_extensions)
    ]


def get_image_files(folder_name, include_subfolders=False):
    return [
        f
        for f in absoluteFilePaths(folder_name, include_subfolders)
        if f.lower().endswith(image_extensions)
    ]


def is_image_file(file_name: str):
    return file_name.lower().endswith(image_extensions)


def is_video_file(file_name: str):
    return file_name.lower().endswith(video_extensions)


def is_file_exists(file_path: str) -> bool:
    if not file_path:
        return False
    return Path(file_path).is_file()


def get_file_type(file_name):
    if is_image_file(file_name):
        return "image"
    if is_video_file(file_name):
        return "video"
    return None


@dataclass(frozen=True)
class MediaMetadata:
    """Metadata used to sort and filter the target media list.

    Populated by probe_media_metadata() in the loader thread so the GUI thread
    never has to open a media file just to sort the list.
    """

    width: int = 0
    height: int = 0
    total_frames: int = 0
    frame_rate: float = 0.0
    bitrate_kbits: float = 0.0

    @property
    def pixels(self) -> int:
        return self.width * self.height


def probe_media_metadata(media_file_path, file_type) -> Optional[MediaMetadata]:
    """Read dimensions/length of a media file without decoding its pixels.

    Images are read header-only via PIL and videos are queried through OpenCV
    properties, so this stays cheap enough to run once per file while scanning a
    folder.  Returns None for webcams and for anything that cannot be probed.
    """
    if file_type == "image":
        try:
            with Image.open(media_file_path) as img:
                width, height = img.size
                if img.getexif().get(274) in (5, 6, 7, 8):
                    width, height = height, width
        except Exception as e:
            print(f"[WARN] Could not read image metadata for {media_file_path}: {e}")
            return None
        # A still image is one frame; that keeps images sortable by length too.
        return MediaMetadata(width=int(width), height=int(height), total_frames=1)

    if file_type != "video":
        return None

    cap = None
    try:
        cap = cv2.VideoCapture(str(media_file_path))
        if not cap.isOpened():
            return None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_rate = float(cap.get(cv2.CAP_PROP_FPS))
        bitrate_kbits = float(cap.get(cv2.CAP_PROP_BITRATE))
    except Exception as e:
        print(f"[WARN] Could not read video metadata for {media_file_path}: {e}")
        return None
    finally:
        if cap is not None:
            cap.release()

    # CAP_PROP_FRAME_* reports the stored frame size, so a rotated video needs its
    # dimensions swapped to match what the user actually sees.
    if get_video_rotation(str(media_file_path)) in (90, 270):
        width, height = height, width

    return MediaMetadata(
        width=max(0, width),
        height=max(0, height),
        total_frames=max(0, total_frames),
        frame_rate=max(0.0, frame_rate),
        bitrate_kbits=max(0.0, bitrate_kbits),
    )


def get_scaled_resolution(
    media_width: Optional[int] = None,
    media_height: Optional[int] = None,
    max_width: Optional[int] = None,
    max_height: Optional[int] = None,
    media_capture: Optional[cv2.VideoCapture] = None,
) -> tuple[int, int]:
    """
    Calculates scaled dimensions for media to fit within given bounds while maintaining aspect ratio.

    This function can determine the source dimensions in two ways:
    1. Directly from the `media_width` and `media_height` arguments.
    2. By extracting them from a `cv2.VideoCapture` object if the dimensions are not provided.

    If the original dimensions are larger than the bounds (`max_width`, `max_height`),
    it scales them down proportionally.

    Args:
        media_width (int, optional): The original width of the media. Defaults to None.
        media_height (int, optional): The original height of the media. Defaults to None.
        max_width (int, optional): The maximum allowed width. Defaults to 1920.
        max_height (int, optional): The maximum allowed height. Defaults to 1080.
        media_capture (cv2.VideoCapture, optional): A video capture object to get dimensions from if they are not provided. Defaults to None.

    Returns:
        tuple[int, int]: A tuple containing the new scaled (width, height).
    """
    # Set default maximum bounds if not provided.
    if max_width is None:
        max_width = 1920
    if max_height is None:
        max_height = 1080

    # If dimensions are not provided, try to get them from the video capture object.
    if (
        (media_width is None or media_height is None)
        and media_capture
        and media_capture.isOpened()
    ):
        media_width = media_capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        media_height = media_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)

    # If dimensions are still not available, we cannot proceed.
    if (
        media_width is None
        or media_height is None
        or media_width == 0
        or media_height == 0
    ):
        return 0, 0  # Return a zero size if dimensions are invalid.

    # Check if the media dimensions exceed the maximum bounds.
    if media_width > max_width or media_height > max_height:
        # Calculate the scaling ratio for width and height.
        width_scale = max_width / media_width
        height_scale = max_height / media_height

        # Use the smaller ratio to ensure the media fits entirely within the bounds.
        scale = min(width_scale, height_scale)

        # Apply the scaling factor to the dimensions.
        scaled_width = media_width * scale
        scaled_height = media_height * scale

        return max(1, int(scaled_width)), max(1, int(scaled_height))

    # If the media is already within bounds, return its original dimensions.
    return max(1, int(media_width)), max(1, int(media_height))


def get_video_rotation(media_path: str) -> int:
    """
    Uses ffprobe to retrieve the video rotation metadata using a recursive search strategy.
    This is robust against variations in JSON structure (tags vs side_data_list).
    Returns 0, 90, 180, or 270.
    """

    # If OpenCV (>= 4.8.0) supports auto-rotation, we let it handle the rotation natively.
    # Returning 0 bypasses the slow ffprobe subprocess entirely, which massively
    # speeds up directory scanning and thumbnail generation!
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        return 0

    print(
        f"[INFO] Checking video rotation metadata for: {os.path.basename(media_path)}..."
    )

    if not is_ffmpeg_in_path():
        return 0

    try:
        # We select only the first video stream (v:0) to avoid getting audio rotation metadata
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-select_streams",
            "v:0",
            str(media_path),
        ]

        # subprocess.run() is used instead of Popen().communicate() because it kills
        # and reaps the child itself when the timeout fires. A bare Popen leaves
        # ffprobe running after a TimeoutExpired, leaking a process (and its RAM)
        # for every unreachable file scanned.
        process = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )

        if process.returncode != 0:
            print(f"[ERROR] ffprobe failed. Error: {process.stderr}")
            return 0

        data = json.loads(process.stdout)

        # --- Helper: Recursive Search ---
        def find_rotation_value(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k.lower() == "rotation":
                        return v
                    # Recursive call for nested dicts
                    result = find_rotation_value(v)
                    if result is not None:
                        return result
            elif isinstance(obj, list):
                for item in obj:
                    # Recursive call for items in lists
                    result = find_rotation_value(item)
                    if result is not None:
                        return result
            return None

        # Search for 'rotation' anywhere in the JSON
        rotation_raw = find_rotation_value(data)

        if rotation_raw is not None:
            try:
                rotation_angle = int(float(rotation_raw))

                # Normalize angle
                if rotation_angle < 0:
                    rotation_angle += 360
                rotation_angle = rotation_angle % 360

                # Align to standard angles
                if 85 <= rotation_angle <= 95:
                    print("[INFO] Detected video rotation: 90°")
                    return 90
                elif 175 <= rotation_angle <= 185:
                    print("[INFO] Detected video rotation: 180°")
                    return 180
                elif 265 <= rotation_angle <= 275:
                    print("[INFO] Detected video rotation: 270°")
                    return 270
                elif rotation_angle != 0:
                    print(
                        f"[INFO] Found rotation '{rotation_angle}°', but ignoring non-standard angle."
                    )

            except (ValueError, TypeError):
                pass  # Found the key but value wasn't a number

    except Exception as e:
        print(f"[ERROR] Video rotation check failed: {e}")

    print("[INFO] No rotation metadata applied (returning 0).")
    return 0


def _apply_frame_rotation(frame: np.ndarray, angle: int) -> np.ndarray:
    """Applies OpenCV rotation to a frame based on a metadata angle."""
    # The 'rotation: 90' tag typically implies a counter-clockwise rotation
    # to turn landscape (1920x1080) into portrait (1080x1920).
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame


def check_and_warn_vfr(file_path: str) -> None:
    """
    Samples the first 200 frames using ffprobe to accurately detect Variable Frame Rate (VFR).
    Headers are often inaccurate, so analyzing actual packet durations is the safest method.

    Executes asynchronously in a daemon thread to prevent PySide6 main thread freezing.

    Args:
        file_path (str): The absolute path to the video file.

    Returns:
        bool: True if VFR is detected, False otherwise.
    """
    if not file_path or not os.path.isfile(file_path):
        return

    def _vfr_worker(target_path: str) -> None:
        try:
            # We read the packet duration of the first 200 frames.
            # This is virtually instantaneous as it only reads container metadata, not pixel data.
            args = [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=pkt_duration_time",
                "-read_intervals",
                "%+#200",  # Read only the first 200 frames
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                target_path,
            ]
            result = subprocess.run(args, capture_output=True, text=True, timeout=10)

            if result.returncode != 0:
                return

            durations = set()
            for line in result.stdout.strip().split("\n"):
                line = line.strip()
                if line and line != "N/A":
                    try:
                        # Round to 3 decimal places to ignore floating point inaccuracies
                        durations.add(round(float(line), 3))
                    except ValueError:
                        pass

            # If we have more than one distinct frame duration, the video is Variable Frame Rate.
            is_vfr = len(durations) > 1

            if is_vfr:
                print(
                    "[WARN] -------------------------------------------------------------"
                )
                print("[WARN] VARIABLE FRAME RATE (VFR) DETECTED IN SOURCE VIDEO!")
                print(
                    "[WARN] The original media does not maintain a constant framerate."
                )
                print(
                    "[WARN] Audio sync drift may occur during long recordings. For flawless"
                )
                print(
                    "[WARN] results, please transcode your video to Constant Frame Rate"
                )
                print(
                    "[WARN] (CFR) using a tool like Handbrake before processing it here."
                )
                print(
                    "[WARN] -------------------------------------------------------------"
                )
            else:
                print(
                    "[INFO] Video framerate is Constant (CFR). Audio sync should be perfect."
                )

        except Exception as e:
            print(f"[WARN] Could not probe VFR status for {target_path}: {e}")

    # Dispatch the blocking I/O task to a background daemon thread
    vfr_thread = threading.Thread(target=_vfr_worker, args=(file_path,), daemon=True)
    vfr_thread.start()


def benchmark(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()  # Record the start time
        result = func(*args, **kwargs)  # Call the original function
        end_time = time.perf_counter()  # Record the end time
        elapsed_time = end_time - start_time  # Calculate elapsed time
        print(
            f"[INFO] Function '{func.__name__}' executed in {elapsed_time:.6f} seconds."
        )
        return result  # Return the result of the original function

    return wrapper


# --- OPTIMIZED MULTI-THREADING VIDEO LOCKS ---
_capture_locks: Dict[int, threading.Lock] = {}
_locks_mutex = threading.Lock()


def _get_capture_lock(capture_obj: Any) -> threading.Lock:
    """Retrieves or creates a unique thread lock for a specific video capture instance."""
    obj_id = id(capture_obj)
    with _locks_mutex:
        if obj_id not in _capture_locks:
            _capture_locks[obj_id] = threading.Lock()
        return _capture_locks[obj_id]


def open_video_capture(
    media_path: str,
    prefer_gpu: bool = True,
    gpu_id: Optional[int] = None,
    *,
    opencv_open_timeout_ms: int | None = None,
) -> Any:
    """Opens a video capture using optional PyNvVideoCodec NVDEC with OpenCV fallback."""
    from app.processors.video_utils.nv_video_codec import (
        open_video_capture as _open_nv_or_cv,
    )

    return _open_nv_or_cv(
        media_path,
        prefer_gpu=prefer_gpu,
        gpu_id=gpu_id,
        opencv_open_timeout_ms=opencv_open_timeout_ms,
    )


def is_network_media_path(path: str) -> bool:
    """Identify Windows UNC paths and mapped network drives without opening the file."""
    if os.name != "nt":
        return False
    drive, _ = os.path.splitdrive(os.path.normpath(path))
    if drive.startswith(("\\\\?\\", "\\\\.\\")):
        drive = drive[4:]
        if drive.upper().startswith("UNC\\"):
            return True
    elif drive.startswith("\\\\"):
        return True
    if not drive.endswith(":"):
        return False
    from ctypes import c_wchar_p, windll

    return windll.kernel32.GetDriveTypeW(c_wchar_p(drive + "\\")) == 4  # DRIVE_REMOTE


def _finalize_cpu_frame(
    ret: bool,
    frame: Optional[np.ndarray],
    media_rotation: int = 0,
    preview_target_height: Optional[int] = None,
) -> Tuple[bool, Optional[np.ndarray]]:
    """Validates, rotates, and optionally resizes a CPU BGR frame decoded by OpenCV."""
    # Safety check: OpenCV can sometimes return ret=True but a None frame at the stream's end
    if not ret or frame is None:
        return False, None

    # 1. Apply rotation (if necessary)
    if media_rotation != 0:
        frame = _apply_frame_rotation(frame, media_rotation)

    # 2. Apply resizing (if necessary)
    # This is done *after* the lock to avoid holding it during CPU-intensive resizing.
    if preview_target_height is not None:
        try:
            original_height, original_width = frame.shape[:2]
            if original_height == 0:
                return ret, frame  # Avoid division by zero

            target_height = preview_target_height

            # Optimization: Skip resize entirely if target matches original resolution
            if target_height == original_height:
                return ret, frame

            aspect_ratio = original_width / original_height
            target_width = int(target_height * aspect_ratio)

            # Ensure width is even (strict requirement for many video encoders/decoders)
            if target_width % 2 != 0:
                target_width += 1

            # Dynamic interpolation based on scale direction:
            # - INTER_CUBIC: Best trade-off for real-time video upscaling on CPU.
            # - INTER_LANCZOS4: Best quality for upscaling (sharper), but higher CPU cost (8x8 neighborhood).
            # - INTER_AREA: Best quality for downscaling (averaging pixels, avoids moire patterns).
            if target_height > original_height:
                inter_method = cv2.INTER_LANCZOS4
                # inter_method = cv2.INTER_CUBIC
            else:
                inter_method = cv2.INTER_AREA

            frame = cv2.resize(
                frame, (target_width, target_height), interpolation=inter_method
            )
        except Exception as e:
            print(f"[ERROR] Failed to resize frame in preview_mode: {e}")
            # Fallback: return the original (rotated) frame if resize fails
            return ret, frame

    # Return the (potentially rotated and resized) frame
    return ret, frame


def read_frame_gpu(
    capture_obj: Any,
    media_rotation: int = 0,
    preview_target_height: Optional[int] = None,
) -> Tuple[bool, Optional[Union[torch.Tensor, np.ndarray]]]:
    """Reads a frame directly into VRAM when ``capture_obj`` is GPU-backed.

    Returns:
        - ``(True, torch.Tensor[3, H, W] RGB uint8 on CUDA)`` when using ``NvVideoCapture``.
        - ``(True, np.ndarray[H, W, 3] BGR uint8 on CPU)`` when falling back to ``cv2.VideoCapture``.
        - ``(False, None)`` on EOF or read error.
    """
    if capture_obj is None:
        return False, None

    if getattr(capture_obj, "is_gpu_backed", False) and hasattr(
        capture_obj, "read_gpu"
    ):
        capture_lock = _get_capture_lock(capture_obj)
        with capture_lock:
            if getattr(capture_obj, "is_gpu_backed", False):
                ret, frame_gpu = capture_obj.read_gpu(
                    rotation=media_rotation,
                    target_height=preview_target_height,
                )
                if ret and frame_gpu is not None:
                    return True, frame_gpu
                if getattr(capture_obj, "is_gpu_backed", False):
                    return False, None
            # NvVideoCapture switched to OpenCV fallback mid-call: read CPU frame atomically
            ret_cpu, frame_cpu = capture_obj.read()
        return _finalize_cpu_frame(
            ret_cpu, frame_cpu, media_rotation, preview_target_height
        )

    return read_frame(
        capture_obj,
        media_rotation,
        preview_target_height=preview_target_height,
    )


def read_frame(
    capture_obj: Any,
    media_rotation: int = 0,
    preview_target_height: Optional[int] = None,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Reads a single frame from the video capture object in a thread-safe manner,
    applies rotation, and dynamically scales the image if necessary.

    The 'lock' is critical as 'capture_obj' is a shared resource.
    It prevents race conditions between the feeder thread and seek operations.
    """
    if capture_obj is None:
        return False, None

    capture_lock = _get_capture_lock(capture_obj)

    # Fast path for NvVideoCapture: do rotate/resize in VRAM before downloading BGR to CPU.
    if getattr(capture_obj, "is_gpu_backed", False) and hasattr(
        capture_obj, "read_gpu"
    ):
        tensor_chw: Optional[torch.Tensor] = None
        ret_cpu = False
        frame_cpu: Optional[np.ndarray] = None
        did_cpu_fallback = False
        with capture_lock:
            if getattr(capture_obj, "is_gpu_backed", False):
                ret, tensor_chw = capture_obj.read_gpu(
                    rotation=media_rotation,
                    target_height=preview_target_height,
                )
                if not ret or not isinstance(tensor_chw, torch.Tensor):
                    if getattr(capture_obj, "is_gpu_backed", False):
                        return False, None
                    did_cpu_fallback = True
                    ret_cpu, frame_cpu = capture_obj.read()
            else:
                did_cpu_fallback = True
                ret_cpu, frame_cpu = capture_obj.read()
        if did_cpu_fallback:
            return _finalize_cpu_frame(
                ret_cpu, frame_cpu, media_rotation, preview_target_height
            )
        assert isinstance(tensor_chw, torch.Tensor)
        frame_bgr = tensor_chw[[2, 1, 0]].permute(1, 2, 0).contiguous().cpu().numpy()
        del tensor_chw
        return True, frame_bgr

    with capture_lock:
        ret, frame = capture_obj.read()

    return _finalize_cpu_frame(ret, frame, media_rotation, preview_target_height)


def seek_frame(capture_obj: cv2.VideoCapture, frame_number: int) -> bool:
    """
    Seeks a video capture object to a specific frame number in a thread-safe manner.
    Uses the same global lock as read_frame to prevent deadlocks.

    Args:
        capture_obj (cv2.VideoCapture): The shared OpenCV capture object.
        frame_number (int): The frame number to seek to.

    Returns:
        bool: The result of capture_obj.set().
    """
    if capture_obj is None:
        return False
    capture_lock = _get_capture_lock(capture_obj)
    with capture_lock:
        return capture_obj.set(cv2.CAP_PROP_POS_FRAMES, frame_number)


def release_capture(capture_obj: cv2.VideoCapture):
    """
    Releases the OpenCV capture object in a thread-safe manner.
    Uses the same global lock as read_frame to prevent deadlocks.
    """
    if capture_obj is None or not hasattr(capture_obj, "release"):
        return

    obj_id = id(capture_obj)
    capture_lock = _get_capture_lock(capture_obj)

    try:
        with capture_lock:
            if not hasattr(capture_obj, "isOpened") or capture_obj.isOpened():
                capture_obj.release()
    finally:
        with _locks_mutex:
            _capture_locks.pop(obj_id, None)


def media_file_version(path):
    """Return the identity and revision of an on-disk media file."""
    path = os.path.abspath(path)
    try:
        # Preserve the spelling used for I/O; Windows cloud providers can
        # resolve case-folded paths differently even on case-insensitive volumes.
        stat = os.stat(path)
    except OSError:
        return None
    return os.path.normcase(path), stat.st_mtime_ns, stat.st_size, stat.st_ino


def read_image_file(image_path, flags=cv2.IMREAD_COLOR):
    try:
        img_array = np.fromfile(image_path, np.uint8)
        img = cv2.imdecode(img_array, flags)
    except Exception as e:
        print(f"[ERROR] Failed to load {image_path}: {e}")
        return None

    if img is None:
        print("[ERROR] Failed to decode:", image_path)
        return None

    return img  # Return BGR format


def read_image_thumbnail(image_path, metadata, bounds):
    """Use JPEG's native decode scaling when it can satisfy the thumbnail size."""
    flags = cv2.IMREAD_COLOR
    if metadata is not None and Path(image_path).suffix.lower() in (".jpg", ".jpeg"):
        width, height = metadata.width, metadata.height
        if width > 0 and height > 0:
            for divisor, reduced in (
                (8, cv2.IMREAD_REDUCED_COLOR_8),
                (4, cv2.IMREAD_REDUCED_COLOR_4),
                (2, cv2.IMREAD_REDUCED_COLOR_2),
            ):
                if width >= divisor * bounds[0] or height >= divisor * bounds[1]:
                    flags = reduced
                    break
    if flags == cv2.IMREAD_COLOR:
        return read_image_file(image_path)
    frame = read_image_file(image_path, flags)
    return frame if frame is not None else read_image_file(image_path)


def get_output_file_path(
    original_media_path: str,
    output_folder: str,
    media_type: str = "video",
    job_name: Optional[str] = None,
    use_job_name_for_output: bool = False,
    output_file_name: Optional[str] = None,
) -> str:
    """
    Determines the full output path for a processed media file based on a priority system.

    The base name for the output file is determined by the following priorities:
    1. `output_file_name`: If provided and `use_job_name_for_output` is False.
    2. `job_name`: If provided and `use_job_name_for_output` is True.
    3. Fallback: A combination of the original filename and a current timestamp.

    The file extension is determined by the `media_type`.

    Args:
        original_media_path (str): The path of the original input media.
        output_folder (str): The directory where the output file will be saved.
        media_type (str): The type of media ('video' or 'image'), used to determine the extension.
        job_name (str, optional): The name of the current job, used if `use_job_name_for_output` is True.
        use_job_name_for_output (bool): Flag to indicate if the job name should be used for the output filename.
        output_file_name (str, optional): A specific name for the output file.

    Returns:
        str: The fully constructed, absolute path for the output file.
    """
    date_and_time = datetime.now().strftime(r"%Y_%m_%d_%H_%M_%S")
    input_filename = os.path.basename(original_media_path)
    temp_path = Path(input_filename)

    def _sanitize_output_base_name(raw_name: Any) -> str:
        text = str(raw_name).strip()
        text = text.replace("\\", "_").replace("/", "_").replace("..", "_")
        text = re.sub(r'[<>:"|?*\x00-\x1f]', "_", text)
        text = re.sub(r"_+", "_", text).strip(" ._")
        return text

    fallback_stem = _sanitize_output_base_name(temp_path.stem) or "output"
    output_base_name = None

    # --- Filename Priority Logic ---
    # Priority 1: Use the specific `output_file_name` if provided and not overridden by the job name flag.
    if not use_job_name_for_output and output_file_name:
        output_base_name = _sanitize_output_base_name(output_file_name)
    # Priority 2: Use the `job_name` if the corresponding flag is checked.
    elif use_job_name_for_output and job_name:
        output_base_name = _sanitize_output_base_name(job_name)
    # Priority 3 (Fallback): Use the original filename with a timestamp to ensure uniqueness.
    if not output_base_name:
        output_base_name = f"{fallback_stem}_{date_and_time}"

    # --- Extension Logic ---
    if media_type == "video":
        extension = ".mp4"
    elif media_type == "image":
        extension = ".png"  # Default to PNG for processed images.
    elif media_type == "jpegimage":
        extension = ".jpg"  # Default to PNG for processed images.
    else:
        # If media type is unknown, try to preserve the original extension or default to nothing.
        extension = temp_path.suffix if temp_path.suffix else ""

    # --- Final Path Construction ---
    output_filename = f"{output_base_name}{extension}"
    output_file_path = os.path.join(output_folder, output_filename)
    try:
        base_dir = Path(output_folder).resolve()
        candidate = Path(output_file_path).resolve()
        if base_dir not in candidate.parents and candidate != base_dir:
            output_filename = f"{fallback_stem}_{date_and_time}{extension}"
            output_file_path = os.path.join(output_folder, output_filename)
    except Exception:
        pass
    return output_file_path


def is_ffmpeg_in_path():
    if not cmd_exist("ffmpeg"):
        print("[ERROR] FFMPEG Not found in your system!")
        return False
    return True


def cmd_exist(cmd):
    try:
        return shutil.which(cmd) is not None
    except ImportError:
        return any(
            os.access(os.path.join(path, cmd), os.X_OK)
            for path in os.environ["PATH"].split(os.pathsep)
        )


def get_dir_of_file(file_path):
    if file_path:
        return os.path.dirname(file_path)
    return os.path.curdir


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Converts a PyTorch tensor to a PIL Image.
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    if tensor.dim() == 3 and tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    if tensor.dtype == torch.float32 or tensor.dtype == torch.float64:
        tensor = (tensor * 255).clamp(0, 255).byte()
    tensor = tensor.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(tensor)


def calculate_pose_disparity_weight(src_kps: np.ndarray, tgt_kps: np.ndarray) -> float:
    """
    Estimates the 3D pose mismatch (Yaw and Pitch) using 2D distance proxies.
    Returns a weight between 0.0 (extreme mismatch) and 1.0 (perfect match).

    Refactored to include a 'Safe Zone' to prevent penalizing natural facial
    asymmetries, slight head turns, or mouth movements (speaking).
    """
    eps = 1e-5

    def get_proxies(kps: np.ndarray) -> tuple[float, float]:
        left_eye, right_eye, nose = kps[0], kps[1], kps[2]
        left_mouth, right_mouth = kps[3], kps[4]

        # Yaw Proxy: Difference in distance from nose to each eye
        dist_left = float(np.linalg.norm(nose - left_eye))
        dist_right = float(np.linalg.norm(nose - right_eye))
        yaw_proxy = abs(dist_left - dist_right) / (dist_left + dist_right + eps)

        # Pitch Proxy: Ratio of upper face vs lower face
        eye_mid = (left_eye + right_eye) / 2.0
        mouth_mid = (left_mouth + right_mouth) / 2.0
        dist_upper = float(np.linalg.norm(nose - eye_mid))
        dist_lower = float(np.linalg.norm(mouth_mid - nose))
        pitch_proxy = dist_upper / (dist_lower + eps)

        return yaw_proxy, pitch_proxy

    src_yaw, src_pitch = get_proxies(src_kps)
    tgt_yaw, tgt_pitch = get_proxies(tgt_kps)

    yaw_diff = abs(tgt_yaw - src_yaw)
    # Pitch is highly volatile due to mouth opening/closing.
    # We use a relative difference to normalize it.
    pitch_diff = abs(tgt_pitch - src_pitch) / (max(tgt_pitch, src_pitch) + eps)

    # --- YAW SAFE ZONE CALCULATION ---
    # 0.0 to 0.35: Perfectly safe (allows slight turns and natural asymmetry)
    # 0.65+: Severe profile (kills the morph completely)
    yaw_safe_zone = 0.35
    yaw_max_tolerance = 0.65

    if yaw_diff <= yaw_safe_zone:
        yaw_weight = 1.0
    else:
        # Smooth linear decay from 1.0 to 0.0 outside the safe zone
        yaw_weight = 1.0 - (
            (yaw_diff - yaw_safe_zone) / (yaw_max_tolerance - yaw_safe_zone)
        )

    yaw_weight = float(np.clip(yaw_weight, 0.0, 1.0))

    # --- PITCH SAFE ZONE CALCULATION ---
    # 0.0 to 0.40: Perfectly safe (forgives mouth movements and minor nods)
    # 0.80+: Severe vertical tilt
    pitch_safe_zone = 0.40
    pitch_max_tolerance = 0.80

    if pitch_diff <= pitch_safe_zone:
        pitch_weight = 1.0
    else:
        pitch_weight = 1.0 - (
            (pitch_diff - pitch_safe_zone) / (pitch_max_tolerance - pitch_safe_zone)
        )

    pitch_weight = float(np.clip(pitch_weight, 0.0, 1.0))

    # Return the strictest penalty to ensure structural safety of the crop
    return min(yaw_weight, pitch_weight)


def keypoints_adjustments(
    kps_5: np.ndarray,
    parameters: Mapping[str, Any],
    source_kps: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Adjusts facial keypoints for morphing and manual alignments.
    Uses a Local Anisotropic Alignment strategy based on the eye-line.
    Includes a dynamic 3D pose-penalty to prevent affine stretching on profile shots.
    """
    # Create a fresh copy to prevent mutating the original array in shared memory
    kps_5_adj = kps_5.copy()

    if (
        parameters.get("FaceKeypointsReplaceEnableToggle", False)
        and source_kps is not None
    ):
        base_morph_amount = parameters.get("FaceKeypointsReplaceDecimalSlider", 0.0)

        # Only run the complex math if the user actually requested morphing
        if base_morph_amount > 0.0:
            # Dynamically reduce the morph amount based on 3D pose mismatch
            pose_weight = calculate_pose_disparity_weight(source_kps, kps_5_adj)
            morph_amount = base_morph_amount * pose_weight

            if morph_amount > 0.0:
                # 1. Isolate Translation: Center the keypoints
                tgt_centroid = np.mean(kps_5_adj, axis=0)
                src_centroid = np.mean(source_kps, axis=0)

                tgt_centered = kps_5_adj - tgt_centroid
                src_centered = source_kps - src_centroid

                # 2. Find Roll Angles based strictly on the eyes
                angle_tgt = np.arctan2(
                    kps_5_adj[1, 1] - kps_5_adj[0, 1], kps_5_adj[1, 0] - kps_5_adj[0, 0]
                )
                angle_src = np.arctan2(
                    source_kps[1, 1] - source_kps[0, 1],
                    source_kps[1, 0] - source_kps[0, 0],
                )

                # 3. Rotate both faces to be perfectly upright/horizontal (Roll = 0)
                cos_tgt, sin_tgt = np.cos(-angle_tgt), np.sin(-angle_tgt)
                R_flat_tgt = np.array(
                    [[cos_tgt, -sin_tgt], [sin_tgt, cos_tgt]], dtype=np.float32
                )
                tgt_flat = tgt_centered @ R_flat_tgt.T

                cos_src, sin_src = np.cos(-angle_src), np.sin(-angle_src)
                R_flat_src = np.array(
                    [[cos_src, -sin_src], [sin_src, cos_src]], dtype=np.float32
                )
                src_flat = src_centered @ R_flat_src.T

                # 4. Local Anisotropic Scale (Independent X and Y)
                eps = 1e-5
                std_tgt = np.std(tgt_flat, axis=0)
                std_src = np.std(src_flat, axis=0) + eps

                scale_x = std_tgt[0] / std_src[0]
                scale_y = std_tgt[1] / std_src[1]

                # Calculate the average scale to get a baseline reference for the overall face size.
                base_scale = (scale_x + scale_y) / 2.0
                base_scale = max(base_scale, eps)

                # Clamp scaling strictly between 30% and 250% of the baseline to prevent collapse
                scale_x = float(np.clip(scale_x, base_scale * 0.3, base_scale * 2.5))
                scale_y = float(np.clip(scale_y, base_scale * 0.3, base_scale * 2.5))

                # 5. Apply Independent Scaling
                src_flat_scaled = src_flat * np.array(
                    [scale_x, scale_y], dtype=np.float32
                )

                # 6. Rotate back to the Target's original Roll angle
                cos_inv, sin_inv = np.cos(angle_tgt), np.sin(angle_tgt)
                R_unflat = np.array(
                    [[cos_inv, -sin_inv], [sin_inv, cos_inv]], dtype=np.float32
                )

                src_aligned = src_flat_scaled @ R_unflat.T

                # 7. Final translation
                source_kps_aligned = src_aligned + tgt_centroid

                # 8. Apply linear interpolation (Morphing)
                kps_5_adj = (
                    kps_5_adj + morph_amount * (source_kps_aligned - kps_5_adj)
                ).astype(np.float32)

    # --- MANUAL ALIGNMENTS (Sliders) ---
    if parameters.get("FaceAdjEnableToggle", False):
        # 1. Apply spatial translations (X / Y Axis)
        kps_5_adj[:, 0] += parameters.get("KpsXSlider", 0.0)
        kps_5_adj[:, 1] += parameters.get("KpsYSlider", 0.0)

        # 2. Apply spatial scaling
        scale_val = parameters.get("KpsScaleSlider", 0.0)
        if scale_val != 0.0:
            scale_factor = 1.0 + (scale_val / 100.0)
            centroid = np.mean(kps_5_adj, axis=0)
            kps_5_adj = (kps_5_adj - centroid) * scale_factor + centroid

    # 3. Micro-adjustments for individual keypoints
    if (
        parameters.get("LandmarksPositionAdjEnableToggle", False)
        and kps_5_adj.shape[0] >= 5
    ):
        offsets = np.array(
            [
                [
                    parameters.get("EyeLeftXAmountSlider", 0.0),
                    parameters.get("EyeLeftYAmountSlider", 0.0),
                ],
                [
                    parameters.get("EyeRightXAmountSlider", 0.0),
                    parameters.get("EyeRightYAmountSlider", 0.0),
                ],
                [
                    parameters.get("NoseXAmountSlider", 0.0),
                    parameters.get("NoseYAmountSlider", 0.0),
                ],
                [
                    parameters.get("MouthLeftXAmountSlider", 0.0),
                    parameters.get("MouthLeftYAmountSlider", 0.0),
                ],
                [
                    parameters.get("MouthRightXAmountSlider", 0.0),
                    parameters.get("MouthRightYAmountSlider", 0.0),
                ],
            ],
            dtype=np.float32,
        )

        kps_5_adj[:5] += offsets

    return kps_5_adj


# Bounded LRU cache for static target grids to prevent unbounded VRAM growth over long sessions.
_STATIC_GRID_CACHE_MAX = 16
_static_grid_cache: OrderedDict[
    Tuple[int, int, str],
    Tuple[torch.Tensor, torch.Tensor, Any],
] = OrderedDict()
_static_grid_cache_lock = threading.Lock()


def clear_static_grid_cache() -> None:
    """Explicitly releases all cached sampling grid tensors from GPU VRAM."""
    with _static_grid_cache_lock:
        _static_grid_cache.clear()


@torch.no_grad()
def get_grid_for_pasting(
    tform_target_to_source: "trans.SimilarityTransform",
    target_h: int,
    target_w: int,
    source_h: int,
    source_w: int,
    device: torch.device,
    return_target_grid: bool = False,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """
    ULTRA-OPTIMIZED: Generates a sampling grid for grid_sample.
    Uses 1D tensor broadcasting and caches only the lightweight 1D coordinate
    vectors (x, y) in a bounded LRU cache with cross-stream CUDA event
    synchronization (H-06 / MEM-03) instead of retaining a full 2D (1, H, W, 2)
    pixel grid in VRAM.
    """
    grid_key = (target_h, target_w, str(device))

    with _static_grid_cache_lock:
        cached_entry = _static_grid_cache.get(grid_key)
        if cached_entry is not None:
            _static_grid_cache.move_to_end(grid_key)

    if cached_entry is not None:
        x, y, ready_event = cached_entry
        if x.is_cuda:
            cur_stream = torch.cuda.current_stream(x.device)
            if ready_event is not None:
                cur_stream.wait_event(ready_event)
            x.record_stream(cur_stream)
            y.record_stream(cur_stream)
    else:
        y = torch.arange(target_h, device=device, dtype=torch.float32).view(-1, 1)
        x = torch.arange(target_w, device=device, dtype=torch.float32).view(1, -1)

        ready_event = None
        if x.is_cuda:
            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream(x.device))

        with _static_grid_cache_lock:
            if grid_key not in _static_grid_cache:
                if len(_static_grid_cache) >= _STATIC_GRID_CACHE_MAX:
                    _static_grid_cache.popitem(last=False)
                _static_grid_cache[grid_key] = (
                    x,
                    y,
                    ready_event,
                )

    if return_target_grid:
        grid_y = y.expand(target_h, target_w)
        grid_x = x.expand(target_h, target_w)
        target_grid_yx_pixels: Optional[torch.Tensor] = torch.stack(
            (grid_y, grid_x), dim=-1
        ).unsqueeze(0)
    else:
        target_grid_yx_pixels = None

    # Transformation matrix from tform_target_to_source (2x3)
    M = torch.tensor(
        tform_target_to_source.params[0:2, :], dtype=torch.float32, device=device
    )

    # Apply affine transformation using automatic broadcasting -> results in (H, W)
    src_x = x * M[0, 0] + y * M[0, 1] + M[0, 2]
    src_y = x * M[1, 0] + y * M[1, 1] + M[1, 2]

    # Normalize source coordinates directly for grid_sample [-1, 1]
    src_x_norm = (src_x / (source_w - 1.0)) * 2.0 - 1.0
    src_y_norm = (src_y / (source_h - 1.0)) * 2.0 - 1.0

    # Stack to create the final normalized grid: 1 x H x W x 2
    source_grid_normalized_xy = torch.stack((src_x_norm, src_y_norm), dim=-1).unsqueeze(
        0
    )

    return target_grid_yx_pixels, source_grid_normalized_xy


def build_target_face_display_names(
    target_faces_snapshot: dict[Any, Any] | None,
) -> dict[str, str]:
    """Map each target face_id string to its friendly UI name (e.g. 'Face 1')."""
    display_names: dict[str, str] = {}
    if not target_faces_snapshot:
        return display_names
    for idx, (key, target_face) in enumerate(target_faces_snapshot.items(), start=1):
        face_id = getattr(target_face, "face_id", key)
        if face_id is None:
            continue
        friendly_name = str(getattr(target_face, "display_name", "") or "").strip()
        if not friendly_name:
            friendly_name = f"Face {idx}"
        display_names[str(face_id)] = friendly_name
    return display_names


def _is_short_readable_face_id(face_id: Any) -> bool:
    """Return True only for short non-UUID IDs safe to show if display_name is absent."""
    if face_id is None:
        return False
    token = str(face_id).strip()
    return bool(token) and len(token) <= 6 and "-" not in token


def _build_face_bbox_label(
    fface: dict[str, Any], unknown_index: int
) -> tuple[str, int]:
    """Build a short, readable bbox label such as 'Face 1 80%' or 'Unknown 1'.

    Bare legacy dicts containing only ``{"bbox": ...}`` return an empty label so
    callers that only pass raw boxes remain backwards-compatible.
    """
    has_label_metadata = any(
        key in fface
        for key in (
            "display_name",
            "matched_target",
            "match_status",
            "locked_target_id",
            "track_id",
            "match_score",
            "landmarks_rejected",
        )
    )
    if not has_label_metadata:
        return "", unknown_index

    matched_target = fface.get("matched_target")
    match_status = fface.get("match_status")
    landmarks_rejected = bool(fface.get("landmarks_rejected", False))
    match_score = fface.get("match_score")
    is_matched = matched_target is not None or match_status in ("matched", "rescued")

    explicit_name = str(fface.get("display_name") or "").strip()
    if explicit_name:
        base_name = explicit_name
    elif matched_target is not None:
        target_name = str(getattr(matched_target, "display_name", "") or "").strip()
        if target_name:
            base_name = target_name
        else:
            fid = getattr(matched_target, "face_id", None)
            base_name = f"Face {fid}" if _is_short_readable_face_id(fid) else "Face"
    elif is_matched:
        locked_id = fface.get("locked_target_id")
        base_name = (
            f"Face {locked_id}" if _is_short_readable_face_id(locked_id) else "Face"
        )
    else:
        unknown_index += 1
        base_name = f"Unknown {unknown_index}"

    label_parts: list[str] = [base_name]
    if (
        is_matched
        and match_score is not None
        and isinstance(match_score, (int, float))
        and float(match_score) >= 0.0
    ):
        label_parts.append(f"{int(round(float(match_score)))}%")
    if match_status == "rescued":
        label_parts.append("[RESC]")
    if landmarks_rejected:
        label_parts.append("[DRIFT]")

    return " ".join(label_parts), unknown_index


def draw_bounding_boxes_on_detected_faces(
    img: torch.Tensor, det_faces_data: list, color_rgb: list | None = None
) -> torch.Tensor:
    """Draw face bounding boxes and compact friendly labels onto a (C, H, W) uint8 tensor.

    Backwards-compatible with bare ``[{"bbox": ...}]`` dicts. When ``color_rgb``
    is None and diagnostic metadata is present, color-codes each box by state:
    - Red-orange [255, 70, 70]: refined landmarks rejected due to spatial drift/hijack
    - Amber [255, 200, 0]: temporally rescued track
    - Green [0, 230, 80]: matched target face
    - Cyan [90, 180, 255]: unmatched detected face
    """
    _, h, w = img.shape
    max_dimension = max(h, w)
    thickness = max(4, max_dimension // 400)
    unknown_index = 0

    for fface in det_faces_data:
        bbox = fface.get("bbox")
        if bbox is None or len(bbox) < 4:
            continue
        x_min, y_min, x_max, y_max = map(int, bbox[:4])
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(w - 1, x_max), min(h - 1, y_max)
        if x_max <= x_min or y_max <= y_min:
            continue

        matched_target = fface.get("matched_target")
        match_status = fface.get("match_status")
        landmarks_rejected = bool(fface.get("landmarks_rejected", False))
        track_id = fface.get("track_id")
        display_name = str(fface.get("display_name") or "").strip()

        if color_rgb is not None:
            box_color = list(color_rgb)
        elif landmarks_rejected:
            box_color = [255, 70, 70]
        elif match_status == "rescued":
            box_color = [255, 200, 0]
        elif matched_target is not None or match_status == "matched":
            box_color = [0, 230, 80]
        elif (
            track_id is not None
            or match_status is not None
            or display_name.startswith("Unknown")
            or "matched_target" in fface
        ):
            box_color = [90, 180, 255]
        else:
            box_color = [0, 255, 0]

        color_tensor_c11 = torch.tensor(
            box_color, dtype=img.dtype, device=img.device
        ).view(-1, 1, 1)

        img[:, y_min : min(h, y_min + thickness), x_min : x_max + 1] = color_tensor_c11
        img[:, max(0, y_max - thickness + 1) : y_max + 1, x_min : x_max + 1] = (
            color_tensor_c11
        )
        img[:, y_min : y_max + 1, x_min : min(w, x_min + thickness)] = color_tensor_c11
        img[:, y_min : y_max + 1, max(0, x_max - thickness + 1) : x_max + 1] = (
            color_tensor_c11
        )

        label_text, unknown_index = _build_face_bbox_label(fface, unknown_index)
        if label_text:
            font_scale = max(0.35, min(0.65, max_dimension / 4200.0))
            font_thick = 1 if font_scale < 0.60 else 2
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick
            )
            pad_x, pad_y = 4, 2
            pill_w = min(w, text_w + 2 * pad_x)
            pill_h = text_h + baseline + 2 * pad_y
            pill_x1 = x_min
            if pill_x1 + pill_w > w:
                pill_x1 = max(0, w - pill_w)
            pill_x2 = min(w, pill_x1 + pill_w)
            pill_y1 = y_min - pill_h - 2
            if pill_y1 < 0:
                pill_y1 = min(max(0, h - pill_h), y_min + thickness + 2)
            pill_y2 = min(h, pill_y1 + pill_h)
            if pill_x2 > pill_x1 + 4 and pill_y2 > pill_y1 + 4:
                patch_rgb = np.zeros(
                    (pill_y2 - pill_y1, pill_x2 - pill_x1, 3), dtype=np.uint8
                )
                # Dark tinted background matching box color for legibility
                patch_rgb[:, :, 0] = int(box_color[0] * 0.25)
                patch_rgb[:, :, 1] = int(box_color[1] * 0.25)
                patch_rgb[:, :, 2] = int(box_color[2] * 0.25)
                cv2.putText(
                    patch_rgb,
                    label_text,
                    (pad_x, min(pill_y2 - pill_y1 - 2, pad_y + text_h)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    font_thick,
                    cv2.LINE_AA,
                )
                patch_t = (
                    torch.from_numpy(patch_rgb)
                    .permute(2, 0, 1)
                    .to(device=img.device, dtype=img.dtype)
                )
                img[:, pill_y1:pill_y2, pill_x1:pill_x2] = patch_t

    return img


def draw_head_yaw_ring_on_faces(
    img: torch.Tensor,
    det_faces_data: list,
    color_rgb: list | None = None,
) -> torch.Tensor:
    """
    Draw a YawNet head-orientation ring per face, after the ring in the upstream demo.

    img is (C, H, W) uint8 and is modified in place. Faces without a "yawnet_deg" key
    are skipped, so this is safe to call when only some faces were measured.

    The needle points the way the head faces, in the ring convention: 0 = toward the
    camera (drawn DOWN, out of the screen toward the viewer), 90 = right, 180 = away
    (up), 270 = left. In image axes (x right, y down) that is
    dx = sin(theta), dy = cos(theta).
    """
    _color = color_rgb if color_rgb is not None else [0, 200, 255]
    _, h, w = img.shape
    max_dimension = max(h, w)

    color_tensor = torch.tensor(_color, dtype=img.dtype, device=img.device).view(
        -1, 1, 1
    )

    for fface in det_faces_data:
        deg = fface.get("yawnet_deg")
        if deg is None:
            continue

        bbox = fface.get("bbox")
        if bbox is None:
            continue
        x_min, y_min, x_max, y_max = (float(v) for v in bbox[:4])

        # Radius tracks the face so the ring stays legible at any resolution, with a
        # floor for tiny faces and a cap so it never dominates the frame.
        radius = int(
            min(
                max(0.22 * max(x_max - x_min, y_max - y_min), 12.0),
                max_dimension * 0.08,
            )
        )
        thickness = max(1, radius // 8)

        # Anchored just above the face box, pulled inside the frame if it would clip.
        cx = int(round((x_min + x_max) * 0.5))
        cy = int(round(y_min - radius - thickness - 2))
        cx = min(max(cx, radius + thickness), w - radius - thickness - 1)
        cy = min(max(cy, radius + thickness), h - radius - thickness - 1)
        if cx - radius - thickness < 0 or cy - radius - thickness < 0:
            continue

        lo_y, hi_y = cy - radius - thickness, cy + radius + thickness + 1
        lo_x, hi_x = cx - radius - thickness, cx + radius + thickness + 1
        if hi_y > h or hi_x > w:
            continue

        yy = torch.arange(lo_y, hi_y, device=img.device, dtype=torch.float32) - cy
        xx = torch.arange(lo_x, hi_x, device=img.device, dtype=torch.float32) - cx
        dist = torch.sqrt(yy.view(-1, 1) ** 2 + xx.view(1, -1) ** 2)

        ring = (dist >= radius - thickness) & (dist <= radius + thickness)

        # Needle: the set of points within `thickness` of the centre->direction segment.
        theta = math.radians(float(deg))
        dx, dy = math.sin(theta), math.cos(theta)
        # Projection of each pixel onto the unit direction, clamped to the segment.
        proj = (xx.view(1, -1) * dx + yy.view(-1, 1) * dy).clamp(0.0, float(radius))
        perp = torch.sqrt(
            (xx.view(1, -1) - proj * dx) ** 2 + (yy.view(-1, 1) - proj * dy) ** 2
        )
        needle = perp <= thickness

        mask = (ring | needle).unsqueeze(0)
        region = img[:, lo_y:hi_y, lo_x:hi_x]
        img[:, lo_y:hi_y, lo_x:hi_x] = torch.where(mask, color_tensor, region)

    return img


def paint_landmarks_on_image(img: torch.Tensor, landmarks_data: list) -> torch.Tensor:
    """
    OPTIMIZED: Pre-allocates color tensor to avoid GPU memory overhead in the inner loop.
    NOTE: This function expects the input tensor 'img' to be in (H, W, C) format.
    """
    img_out_hwc = img.clone()
    p = 2

    # Extract dimensions correctly based on (H, W, C) format
    h = img_out_hwc.shape[0]
    w = img_out_hwc.shape[1]

    for item in landmarks_data:
        keypoints = item["kps"]
        kcolor = item["color"]
        if keypoints is not None and len(keypoints) in LANDMARK_LINES:
            paint_landmark_lines(img_out_hwc, keypoints)
        elif keypoints is not None:
            # Create color tensor once per face (shape: [3]).
            # PyTorch will automatically broadcast this across the [y, x] slice in the (H, W, C) tensor.
            kcolor_tensor = torch.tensor(kcolor, device=img.device, dtype=img.dtype)

            for kpoint in keypoints:
                kx, ky = int(kpoint[0]), int(kpoint[1])

                y_min = max(0, ky - p // 2)
                y_max = min(h, ky + p // 2 + 1)
                x_min = max(0, kx - p // 2)
                x_max = min(w, kx + p // 2 + 1)

                if y_min < y_max and x_min < x_max:
                    img_out_hwc[y_min:y_max, x_min:x_max] = kcolor_tensor

    return img_out_hwc


def merge_embeddings(
    embeddings: Sequence[np.ndarray],
    merge_type: str = "Mean",
    preserve_norm: bool = False,
) -> np.ndarray:
    """Merge facial identity embeddings on the unit hypersphere.

    Raw ArcFace embeddings carry a norm (~12-30) that correlates with image
    sharpness, frontality, and recognition confidence, whereas saved merged
    embeddings are already unit-normalized (norm ~1.0). To preserve raw-norm
    quality weighting across multiple input faces while still keeping mixed
    saved unit embeddings + raw input faces balanced:

    - Raw vectors (norm > 2.5) receive bounded weights ``clip(norm / med_raw, 0.25, 2.5)``
      so sharper frontal photos naturally carry higher weight without allowing
      extreme outliers to hijack the merge.
    - Already-normalized vectors (norm <= 2.5, or ``preserve_norm=True`` for
      ``CSCSArcFace``) receive uniform weight ``1.0``.

    - ``"Mean"``: quality-weighted spherical mean, re-normalized to unit length.
    - ``"Median"``: rotation-invariant two-stage spherical estimator — a
      Weiszfeld geometric median anchor followed by one-sided MAD/Tukey
      biweight outlier rejection on the unit sphere. On clean sets it stays
      faithful to the cluster identity, while on mixed/noisy sets it actively
      downweights or drops off-angle, blurry, or mismatched faces without
      coordinate-wise shrinkage toward the generic average face.
    """
    if not embeddings:
        return np.array([], dtype=np.float32)

    arrays = [np.asarray(e) for e in embeddings if e is not None]
    if not arrays:
        return np.array([], dtype=np.float32)

    orig_shape = arrays[0].shape
    float_dtypes = [a.dtype for a in arrays if np.issubdtype(a.dtype, np.floating)]
    out_dtype = np.result_type(*float_dtypes) if float_dtypes else np.float32

    unit_vecs: list[np.ndarray] = []
    orig_vecs: list[np.ndarray] = []
    orig_norms: list[float] = []
    for arr in arrays:
        vec = arr.astype(np.float64, copy=False).reshape(-1)
        if not np.all(np.isfinite(vec)):
            continue
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            unit_vecs.append(vec / norm)
            orig_vecs.append(vec)
            orig_norms.append(norm)

    if not unit_vecs:
        return np.zeros(orig_shape, dtype=out_dtype)

    if len(unit_vecs) == 1:
        res_single = orig_vecs[0] if preserve_norm else unit_vecs[0]
        return res_single.reshape(orig_shape).astype(out_dtype, copy=False)

    stacked = np.stack(unit_vecs, axis=0)
    orig_norms_arr = np.asarray(orig_norms, dtype=np.float64)
    is_raw = orig_norms_arr > 1.5

    if preserve_norm or not np.any(is_raw):
        weights = np.ones(len(unit_vecs), dtype=np.float64)
    else:
        med_raw = float(np.median(orig_norms_arr[is_raw]))
        med_denom = max(med_raw, 1e-12)
        weights = np.ones(len(unit_vecs), dtype=np.float64)
        weights[is_raw] = np.clip(orig_norms_arr[is_raw] / med_denom, 0.25, 2.5)

    norm_weights = weights
    if merge_type == "Median":
        if len(unit_vecs) == 2:
            merged = np.sum(stacked * weights[:, None], axis=0)
        else:
            # Stage 1: Unweighted L1 Weiszfeld geometric median anchor on the unit
            # sphere so sharp minority outliers cannot reduce the 50% breakdown point.
            m = np.sum(stacked, axis=0)
            m_norm = float(np.linalg.norm(m))
            if np.isfinite(m_norm) and m_norm > 1e-12:
                m = m / m_norm
            else:
                pair_dists = np.linalg.norm(
                    stacked[:, None, :] - stacked[None, :, :], axis=2
                )
                m = stacked[int(np.argmin(np.sum(pair_dists, axis=1)))].copy()

            for _ in range(20):
                # Chord distance on the unit sphere: ||u_i - m||_2
                diffs = stacked - m[None, :]
                dists = np.linalg.norm(diffs, axis=1)
                inv_d = 1.0 / np.maximum(dists, 1e-6)
                cand = np.sum(stacked * inv_d[:, None], axis=0)
                cand_norm = float(np.linalg.norm(cand))
                if not np.isfinite(cand_norm) or cand_norm <= 1e-12:
                    break
                cand = cand / cand_norm
                if float(np.linalg.norm(cand - m)) < 1e-7:
                    m = cand
                    break
                m = cand

            # Stage 2: One-sided MAD/Tukey biweight refinement with raw-norm quality
            # weighting applied only after outliers are suppressed/rejected.
            for _ in range(15):
                dists = np.linalg.norm(stacked - m[None, :], axis=1)
                med_d = float(np.median(dists))
                mad = float(np.median(np.abs(dists - med_d)))
                scale = max(1.4826 * mad, 0.10)
                z = np.maximum(0.0, dists - med_d) / (3.0 * scale)
                rw = np.where(z < 1.0, (1.0 - z * z) ** 2, 0.0)
                eff_w = weights * rw
                cand = np.sum(stacked * eff_w[:, None], axis=0)
                cand_norm = float(np.linalg.norm(cand))
                if not np.isfinite(cand_norm) or cand_norm <= 1e-12:
                    break
                norm_weights = eff_w
                cand = cand / cand_norm
                if float(np.linalg.norm(cand - m)) < 1e-7:
                    m = cand
                    break
                m = cand
            merged = m
    else:
        merged = np.sum(stacked * weights[:, None], axis=0)

    final_norm = float(np.linalg.norm(merged))
    if np.isfinite(final_norm) and final_norm > 1e-12:
        merged = merged / final_norm
        if preserve_norm:
            w_sum = float(np.sum(norm_weights))
            if np.isfinite(w_sum) and w_sum > 1e-12:
                target_norm = float(np.sum(orig_norms_arr * norm_weights) / w_sum)
            else:
                target_norm = float(np.mean(orig_norms_arr))
            merged = merged * target_norm
    else:
        merged = np.zeros_like(merged)

    return merged.reshape(orig_shape).astype(out_dtype, copy=False)
