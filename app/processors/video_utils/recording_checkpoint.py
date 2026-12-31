"""Durable recording checkpoints for independently finalized video segments."""

import hashlib
from contextlib import contextmanager, nullcontext
from fractions import Fraction
import json
import struct
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from tempfile import TemporaryFile
from threading import Event, Thread
from time import perf_counter
import uuid


class CheckpointError(RuntimeError):
    """A recording cannot safely be resumed from its checkpoint."""


class RecoveryDependencyUnavailable(CheckpointError):
    """An external recovery dependency could not be read."""


def _run_mux(args: list[str], progress=None, *, idle_timeout: float = 120):
    """Run stream-copy export with a deadline that advances with FFmpeg."""
    options = [args[0], "-progress", "pipe:1", "-nostats", *args[1:]]
    records: Queue[str | None] = Queue()
    with TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as errors:
        with subprocess.Popen(
            options,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:

            def read_progress():
                try:
                    for line in process.stdout:
                        records.put(line.strip())
                finally:
                    records.put(None)

            reader = Thread(target=read_progress, daemon=True)
            reader.start()
            last_progress = last_report = perf_counter()
            sizes = {"out_time_us": 0, "total_size": 0}
            try:
                while True:
                    try:
                        record = records.get(timeout=0.5)
                    except Empty:
                        record = ""
                    if record is None:
                        break
                    now = perf_counter()
                    key, _, value = record.partition("=")
                    if (
                        key in sizes
                        and value.lstrip("-").isdigit()
                        and int(value) > sizes[key]
                    ):
                        sizes[key] = int(value)
                        last_progress = now
                        if progress is not None:
                            progress()
                        if now - last_report >= 10:
                            print(
                                f"[INFO] Recovery: muxed {sizes['out_time_us'] / 1e6:.1f}s, "
                                f"{sizes['total_size']} bytes.",
                                flush=True,
                            )
                            last_report = now
                    if now - last_progress >= idle_timeout:
                        raise CheckpointError(
                            f"FFmpeg export made no progress for {idle_timeout:g}s"
                        )
                exit_code = process.wait(timeout=idle_timeout)
            finally:
                if process.poll() is None:
                    process.kill()
                reader.join(timeout=1)
        errors.seek(0)
        return subprocess.CompletedProcess(options, exit_code, stderr=errors.read())


def _resolve_path(path: Path | str, *, strict: bool = False) -> Path:
    """Resolve normally, with a lexical fallback for limited Windows providers."""
    candidate = Path(path)
    try:
        return candidate.resolve(strict=strict)
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 1005:
            raise
        # Some mapped drives and network providers do not implement the
        # canonical-path query used by Path.resolve(). Ordinary open/stat
        # operations still work, and strict callers subsequently validate the
        # path by opening and hashing it.
        return Path(os.path.abspath(os.fspath(candidate)))


@contextmanager
def report_recovery_wait(message: str):
    started = perf_counter()
    finished = Event()

    def report():
        while not finished.wait(10):
            print(
                f"[INFO] Recovery: {message} ({perf_counter() - started:.0f}s elapsed).",
                flush=True,
            )

    print(f"[INFO] Recovery: {message}.", flush=True)
    reporter = Thread(target=report, daemon=True)
    reporter.start()
    try:
        yield
    finally:
        finished.set()
        reporter.join()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        last_report = perf_counter()
        hashed = 0
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            hashed += len(block)
            now = perf_counter()
            if now - last_report >= 10 and size:
                print(
                    f"[INFO] Recovery: checking {path.name}, {min(100, 100 * hashed / size):.0f}%.",
                    flush=True,
                )
                last_report = now
    return digest.hexdigest()


def _file_stamp(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _source_fingerprint(path: Path, size: int) -> str:
    """Identify large source media with bounded reads spread over the file."""
    span = max(0, size - 65536)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for offset in sorted({span * index // 8 for index in range(9)}):
            stream.seek(offset)
            digest.update(stream.read(65536))
    return digest.hexdigest()


def _source_identity(path: Path) -> dict:
    stamp = _file_stamp(path)
    digest = _source_fingerprint(path, stamp[2])
    if _file_stamp(path) != stamp:
        raise CheckpointError(f"Source media changed during validation: {path}")
    return {"path": str(path), "stamp": list(stamp), "sample_sha256": digest}


def _verify_source_identity(item: dict) -> None:
    path = Path(item["path"])
    stamp = _file_stamp(path)
    if (
        list(stamp) != item["stamp"]
        or _source_fingerprint(path, stamp[2]) != item["sample_sha256"]
        or _file_stamp(path) != stamp
    ):
        raise CheckpointError(f"Source media changed: {path}")


def _write_json_atomic(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _probe_segment(path: Path, *, finalized: bool = False) -> tuple[int, list[dict]]:
    # The encoder writes one video sample per output frame. Fragmented MP4
    # may lack a track-level sample count, so count demuxed packets instead.
    count_field = "nb_frames" if finalized else "nb_read_packets"
    try:
        progress = (
            nullcontext()
            if finalized
            else report_recovery_wait(f"checking video packets in {path.name}")
        )
        with progress:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    *([] if finalized else ["-count_packets"]),
                    "-show_data_hash",
                    "sha256",
                    "-show_entries",
                    "stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,"
                    f"time_base,sample_rate,channels,channel_layout,{count_field},"
                    "extradata_hash",
                    "-of",
                    "json",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120 if finalized else 600,
            )
        if result.stderr.strip():
            raise CheckpointError(
                f"ffprobe reported errors for {path}: {result.stderr}"
            )
        streams = json.loads(result.stdout)["streams"]
        videos = [stream for stream in streams if stream.get("codec_type") == "video"]
        if len(videos) != 1:
            raise CheckpointError(f"Expected one video stream in {path}")
        if finalized and videos[0].get(count_field) in (None, "N/A"):
            return _probe_segment(path)
        count = int(videos[0][count_field])
        signature = [
            {key: value for key, value in stream.items() if key != count_field}
            for stream in streams
        ]
        return count, signature
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip() or f"exit code {exc.returncode}"
        raise CheckpointError(f"Cannot validate segment {path}: {detail}") from exc
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise CheckpointError(f"Cannot validate segment {path}: {exc}") from exc


_MOV_CONTAINER_SUFFIXES = frozenset(
    {".mp4", ".mov", ".m4v", ".m4a", ".3gp", ".3g2", ".mj2"}
)
_ISOBMFF_BOX_TYPES = frozenset(
    {b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"pnot", b"uuid", b"meta"}
)


def _is_mov_container(path: Path) -> bool:
    """Return True when the file header begins with an ISO BMFF / QuickTime atom."""
    try:
        with path.open("rb") as stream:
            header = stream.read(8)
    except OSError:
        return False
    return len(header) == 8 and header[4:8] in _ISOBMFF_BOX_TYPES


def _source_input_options(path: Path) -> list[str]:
    # Chapters are outside the audio and video streams used by recovery.
    # Only pass the MOV/MP4 demuxer's -ignore_chapters option when the file
    # actually begins with an ISO BMFF / QuickTime atom (not e.g. MPEG-TS named .mp4).
    if path.suffix.lower() in _MOV_CONTAINER_SUFFIXES and _is_mov_container(path):
        return ["-ignore_chapters", "1"]
    return []


def _strip_ignore_chapters(args: list[str]) -> list[str] | None:
    try:
        idx = args.index("-ignore_chapters")
    except ValueError:
        return None
    end = (
        idx + 2
        if idx + 1 < len(args) and not args[idx + 1].startswith("-")
        else idx + 1
    )
    return args[:idx] + args[end:]


def _source_audio_timing(path: Path) -> tuple[bool, float]:
    """Check for source audio and read the video origin in FFmpeg input time."""
    probe_args = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,start_time:format=start_time",
        "-of",
        "json",
        *_source_input_options(path),
        str(path),
    ]
    try:
        try:
            result = subprocess.run(
                probe_args,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        except subprocess.CalledProcessError as exc:
            stripped = _strip_ignore_chapters(probe_args)
            if (
                stripped is not None
                and "ignore_chapters" in (exc.stderr or "").lower()
            ):
                result = subprocess.run(
                    stripped,
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                )
            else:
                raise
        data = json.loads(result.stdout)
        streams = data["streams"]
        if not isinstance(streams, list) or any(
            not isinstance(stream, dict)
            or not isinstance(stream.get("codec_type"), str)
            for stream in streams
        ):
            raise ValueError("Invalid source stream metadata")
        video = next(
            (stream for stream in streams if stream["codec_type"] == "video"), None
        )
        if video is None:
            raise ValueError("Source video stream is missing")
        if result.stderr.strip():
            print(
                f"[WARN] Recovery: source metadata probe diagnostics for {path}: {result.stderr.strip()}",
                flush=True,
            )
        has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
        if not has_audio:
            return False, 0.0
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        raise CheckpointError(f"Cannot inspect source audio {path}: {exc}") from exc
    try:
        offset = float(video["start_time"]) - float(data["format"]["start_time"])
        return True, max(0.0, offset) if math.isfinite(offset) else 0.0
    except (ValueError, TypeError, KeyError):
        return True, 0.0


def probe_capped_video_timing(path: Path, fps: float) -> tuple[int | None, float]:
    """Read a duration estimate and video start offset from stream metadata."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=duration_ts,time_base,start_time:format=start_time",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            encoding="utf-8",
            timeout=3,
        )
        data = json.loads(result.stdout)
        video = data["streams"][0]
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        IndexError,
    ) as exc:
        print(
            f"[WARN] Recovery: could not read capped video timing metadata: {exc}",
            flush=True,
        )
        return None, 0.0
    try:
        offset = max(
            0.0,
            float(
                Fraction(video["start_time"]) - Fraction(data["format"]["start_time"])
            ),
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        offset = 0.0
    try:
        ticks = (
            int(video["duration_ts"])
            * Fraction(video["time_base"])
            * Fraction(f"{fps:.6f}")
        )
        return (
            max(1, math.floor(ticks + Fraction(1, 2))) if ticks > 0 else None
        ), offset
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None, offset


def _complete_fragment_end(path: Path) -> int:
    """Return the end of the last complete moof/mdat pair without reading video data."""
    limit = path.stat().st_size
    end = 0
    pending = False
    with path.open("rb") as stream:
        while stream.tell() + 8 <= limit:
            start = stream.tell()
            size, kind = struct.unpack(">I4s", stream.read(8))
            header_size = 8
            if size == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    break
                size = struct.unpack(">Q", extended)[0]
                header_size = 16
            if size < header_size or start + size > limit:
                break
            if kind == b"moof":
                pending = True
            elif kind == b"mdat" and pending:
                end = start + size
                pending = False
            stream.seek(start + size)
    return end


class RecordingCheckpoint:
    """Store an ordered segment plan and only advance after validation."""

    VERSION = 1

    def __init__(self, manifest: Path, data: dict):
        self.manifest = manifest.resolve()
        self.directory = self.manifest.parent
        self.data = data
        self.work_directory = Path(data["work_directory"])
        if not self.work_directory.is_absolute():
            raise CheckpointError("Recording work directory must be absolute")
        self._work_prefix = f"recovery-{self.manifest.stem}-"
        self._verified_stats: dict[Path, tuple[int, int, int, int]] = {}

    def _verify_file(self, path: Path, digest: str) -> None:
        stamp = _file_stamp(path)
        if self._verified_stats.get(path) != stamp:
            if _file_hash(path) != digest:
                raise CheckpointError(f"{path} changed since checkpoint")
            self._verified_stats[path] = stamp

    def _verify_dependency(self, item: dict) -> None:
        path = Path(item["path"])
        if "sample_sha256" in item:
            stamp = _file_stamp(path)
            if self._verified_stats.get(path) != stamp:
                _verify_source_identity(item)
                self._verified_stats[path] = stamp
        else:
            self._verify_file(path, item["sha256"])

    @classmethod
    def create(
        cls,
        manifest: Path,
        media: Path,
        workspace: Path,
        segments: list[tuple[int, int]],
        *,
        work_directory: Path,
        selected_ranges: bool = False,
        full_video_end: int | None = None,
        verified_dependencies: tuple[dict, ...] | list[dict] = (),
    ) -> "RecordingCheckpoint":
        manifest = manifest.resolve()
        media = _resolve_path(media, strict=True)
        workspace = _resolve_path(workspace, strict=True)
        if not segments or any(
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 0
            or end < start
            for start, end in segments
        ):
            raise CheckpointError("Invalid segment plan")
        if not selected_ranges and any(
            segments[i][0] != segments[i - 1][1] + 1 for i in range(1, len(segments))
        ):
            raise CheckpointError("Recording segments must be contiguous")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        work_directory = work_directory.resolve()
        work_directory.mkdir(parents=True, exist_ok=True)
        if manifest.exists():
            raise CheckpointError(f"Checkpoint already exists: {manifest}")
        verified_media = next(
            (item for item in verified_dependencies if item["path"] == str(media)), None
        )
        media_identity = (
            verified_media
            if verified_media and "sample_sha256" in verified_media
            else _source_identity(media)
        )
        media_stamp = _file_stamp(media)
        if media_identity["stamp"] != list(media_stamp):
            raise CheckpointError(f"Source changed during validation: {media}")
        data = {
            "version": cls.VERSION,
            "media": media_identity,
            "workspace": {"path": str(workspace), "sha256": _file_hash(workspace)},
            "segments": [[start, end] for start, end in segments],
            "completed": [],
            "selected_ranges": selected_ranges,
            "work_directory": str(work_directory),
        }
        if full_video_end is not None:
            data["full_video_end"] = full_video_end
        _write_json_atomic(manifest, data)
        checkpoint = cls(manifest, data)
        checkpoint._verified_stats[media] = media_stamp
        checkpoint._verified_stats[workspace] = _file_stamp(workspace)
        return checkpoint

    @classmethod
    def load(cls, manifest: Path) -> "RecordingCheckpoint":
        manifest = manifest.resolve(strict=True)
        try:
            with manifest.open(encoding="utf-8") as stream:
                data = json.load(stream)
            if not isinstance(data, dict) or data["version"] != cls.VERSION:
                raise CheckpointError("Unsupported checkpoint format")
            segments = data["segments"]
            completed = data["completed"]
            if (
                not isinstance(segments, list)
                or not segments
                or not isinstance(completed, list)
                or len(completed) > len(segments)
            ):
                raise CheckpointError("Invalid checkpoint segment plan")
            for segment in segments:
                if (
                    not isinstance(segment, list)
                    or len(segment) != 2
                    or any(type(value) is not int for value in segment)
                    or segment[0] < 0
                    or segment[1] < segment[0]
                ):
                    raise CheckpointError("Invalid checkpoint segment range")
            if not isinstance(data.get("selected_ranges", False), bool):
                raise CheckpointError("Invalid checkpoint range mode")
            if not data.get("selected_ranges", False) and any(
                segments[i][0] != segments[i - 1][1] + 1
                for i in range(1, len(segments))
            ):
                raise CheckpointError("Checkpoint segments are not contiguous")
            checkpoint = cls(manifest, data)
            for key in ("media", "workspace"):
                item = data[key]
                try:
                    checkpoint._verify_dependency(item)
                except CheckpointError as exc:
                    raise CheckpointError(
                        f"{key} changed since recording started"
                    ) from exc
            names = set()
            updated_frame_counts = False
            for index, item in enumerate(completed):
                if not isinstance(item, dict):
                    raise CheckpointError("Invalid or duplicate completed segment")
                if item.get("skipped_only") is True:
                    start, end = segments[index]
                    skipped = item.get("skipped_frames")
                    if skipped != list(range(start, end + 1)) or any(
                        other in item for other in ("file", "sha256", "streams")
                    ):
                        raise CheckpointError("Invalid skipped-only segment")
                    continue
                if not isinstance(item.get("file"), str):
                    raise CheckpointError("Invalid or duplicate completed segment")
                name = os.path.normcase(item["file"])
                if name in names:
                    raise CheckpointError("Invalid or duplicate completed segment")
                names.add(name)
                validated = checkpoint._validate_segment(index, item["file"], item)
                if "frames" not in item:
                    completed[index] = validated
                    updated_frame_counts = True
            if updated_frame_counts:
                _write_json_atomic(manifest, data)
            checkpoint.recover_fragment()
            return checkpoint
        except CheckpointError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise CheckpointError(f"Cannot load checkpoint: {exc}") from exc

    def _validate_segment(
        self,
        index: int,
        filename: str,
        expected: dict | None = None,
        skipped_frames: list[int] | None = None,
        probe_result: tuple[int, list[dict]] | None = None,
        last_frame: int | None = None,
    ) -> dict:
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise CheckpointError("Invalid segment filename")
        if not filename.startswith(self._work_prefix):
            raise CheckpointError("Segment belongs to a different recording")
        path = self.work_directory / filename
        if path.is_symlink() or not path.is_file():
            raise CheckpointError(f"Segment is missing or is a symlink: {path}")
        start, end = self.data["segments"][index]
        if last_frame is not None:
            end = last_frame
        skipped = (
            expected.get("skipped_frames", [])
            if expected is not None
            else list(skipped_frames or [])
        )
        if (
            any(type(frame) is not int for frame in skipped)
            or len(skipped) != len(set(skipped))
            or any(frame < start or frame > end for frame in skipped)
        ):
            raise CheckpointError(f"Invalid skipped frames for segment {path}")
        stamp = _file_stamp(path)
        if expected is None:
            count, signature = (
                probe_result if probe_result is not None else _probe_segment(path)
            )
            digest = _file_hash(path)
        else:
            digest = expected["sha256"]
            self._verify_file(path, digest)
            count, signature = (
                (expected["frames"], expected["streams"])
                if "frames" in expected
                else _probe_segment(path)
            )
        expected_count = end - start + 1 - len(skipped)
        if type(count) is not int or count <= 0 or count != expected_count:
            raise CheckpointError(
                f"Segment {path} has {count} frames, expected {expected_count}"
            )
        if not isinstance(signature, list) or any(
            not isinstance(stream, dict) for stream in signature
        ):
            raise CheckpointError(f"Invalid segment streams: {path}")
        if sum(stream.get("codec_type") == "video" for stream in signature) != 1:
            raise CheckpointError(f"Expected one video stream in {path}")
        item = {
            "file": filename,
            "sha256": digest,
            "streams": signature,
            "frames": count,
        }
        if skipped:
            item["skipped_frames"] = sorted(skipped)
        if expected is not None and item != {"frames": count, **expected}:
            raise CheckpointError(f"Segment changed since checkpoint: {path}")
        prior_signature = next(
            (
                item["streams"]
                for item in self.data["completed"][:index]
                if not item.get("skipped_only")
            ),
            None,
        )
        if prior_signature is not None and signature != prior_signature:
            raise CheckpointError(f"Segment streams are incompatible: {path}")
        if _file_stamp(path) != stamp:
            raise CheckpointError(f"Segment changed during validation: {path}")
        self._verified_stats[path] = stamp
        return item

    def commit_segment(
        self, path: Path, skipped_frames: list[int] | None = None
    ) -> None:
        index = len(self.data["completed"])
        if index >= len(self.data["segments"]):
            raise CheckpointError("All segments are already committed")
        start, end = self.data["segments"][index]
        self.finish_partial(path, end, skipped_frames, keep_tail=True)
        print(
            f"[INFO] Recovery: committed {Path(path).name}, frames {start}..{end}, "
            f"skipped={len(skipped_frames or ())}.",
            flush=True,
        )

    def commit_skipped_segment(self) -> None:
        """Commit a planned segment for which every source frame was skipped."""
        index = len(self.data["completed"])
        if index >= len(self.data["segments"]):
            raise CheckpointError("All segments are already committed")
        start, end = self.data["segments"][index]
        updated = dict(self.data)
        updated["completed"] = [
            *self.data["completed"],
            {
                "skipped_only": True,
                "skipped_frames": list(range(start, end + 1)),
            },
        ]
        _write_json_atomic(self.manifest, updated)
        self.data = updated

    def finish_partial(
        self,
        path: Path,
        last_frame: int,
        skipped_frames: list[int] | None = None,
        *,
        keep_tail: bool = False,
        probe_result: tuple[int, list[dict]] | None = None,
        video_eof: bool | None = None,
    ) -> None:
        """Commit a closed, shortened final segment for a manual stop."""
        index = len(self.data["completed"])
        if index >= len(self.data["segments"]):
            raise CheckpointError("All segments are already committed")
        start, end = self.data["segments"][index]
        if type(last_frame) is not int or not start <= last_frame <= end:
            raise CheckpointError("Invalid partial segment end")
        path = Path(path)
        if path.parent.resolve() != self.work_directory:
            raise CheckpointError("Segment must be inside its work directory")
        if any(item.get("file") == path.name for item in self.data["completed"]):
            raise CheckpointError("Segment is already committed")
        updated = dict(self.data)
        updated["segments"] = [
            *self.data["segments"][:index],
            [start, last_frame],
        ]
        if keep_tail:
            if last_frame < end:
                updated["segments"].append([last_frame + 1, end])
            updated["segments"].extend(self.data["segments"][index + 1 :])
        if video_eof is True:
            updated["full_video_end"] = last_frame
        elif video_eof is False:
            updated.pop("full_video_end", None)
        item = self._validate_segment(
            index,
            path.name,
            skipped_frames=skipped_frames,
            probe_result=probe_result,
            last_frame=last_frame,
        )
        updated["completed"] = [*self.data["completed"], item]
        _write_json_atomic(self.manifest, updated)
        self.data = updated

    def extend_final_range(self, end: int) -> None:
        index = len(self.data["completed"])
        segments = self.data["segments"]
        if self.data["selected_ranges"] or index != len(segments) - 1:
            raise CheckpointError("Only the active continuous recording can grow")
        start, previous_end = segments[index]
        if end > previous_end:
            updated = {**self.data, "segments": [*segments[:index], [start, end]]}
            _write_json_atomic(self.manifest, updated)
            self.data = updated

    @property
    def fragment_path(self) -> Path:
        return (
            self.work_directory
            / f"{self._work_prefix}{len(self.data['completed']):06d}.mp4"
        )

    def discard_work_files(self) -> None:
        """Clean only this recording's named files in a shared temp directory."""
        removed = failed = 0
        for path in self.work_directory.glob(f"{self._work_prefix}*"):
            if path.suffix not in (".mp4", ".skips"):
                continue
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError as exc:
                failed += 1
                print(f"[WARN] Recovery: could not remove {path}: {exc}", flush=True)
        print(
            f"[INFO] Recovery: work file cleanup finished, removed={removed}, failed={failed}.",
            flush=True,
        )

    @property
    def fps_grid_path(self) -> Path:
        return self.manifest.with_suffix(".fps-grid")

    def remember_fps_frame(self, frame_number: int, frame) -> None:
        digest = hashlib.sha256(frame).hexdigest()
        with self.fps_grid_path.open("ab") as stream:
            stream.write(f"{frame_number} {digest}\n".encode("ascii"))

    def fps_grid_anchors(self, resume_frame: int, fps: int) -> dict[int, str]:
        anchors = {}
        try:
            with self.fps_grid_path.open("rb") as stream:
                for row in stream:
                    if not row.endswith(b"\n"):
                        break
                    parts = row.split()
                    if len(parts) != 2 or not parts[0].isdigit() or len(parts[1]) != 64:
                        continue
                    number, digest = parts
                    frame_number = int(number)
                    if resume_frame - 3 * fps <= frame_number < resume_frame:
                        anchors[frame_number] = digest.decode("ascii")
        except (OSError, ValueError):
            return {}
        overlap = dict(sorted(anchors.items())[-2:])
        return overlap if len(set(overlap.values())) == 2 else {}

    def prepare_work_file(self) -> Path:
        index = len(self.data["completed"])
        if index == len(self.data["segments"]):
            raise CheckpointError("All recording ranges are complete")
        path = self.fragment_path
        candidates = (path, path.with_suffix(".skips"))
        protected = {
            _resolve_path(self.data[key]["path"]) for key in ("media", "workspace")
        }
        if any(item.get("file") == path.name for item in self.data["completed"]):
            raise CheckpointError(f"File is already committed: {path}")
        for candidate in candidates:
            if _resolve_path(candidate) in protected:
                raise CheckpointError(
                    f"Work file is a recording dependency: {candidate}"
                )
            if candidate.is_symlink() or (
                candidate.exists() and not candidate.is_file()
            ):
                raise CheckpointError(f"Invalid recording work file: {candidate}")
        for candidate in candidates:
            candidate.unlink(missing_ok=True)
        start, end = self.data["segments"][index]
        print(
            f"[INFO] Recovery: opening {path} for processing frames {start}..{end}.",
            flush=True,
        )
        return path

    def record_gap(self, start: int, end: int) -> None:
        if start <= end:
            # Persist the mapping before passing later frames to the encoder.
            with self.fragment_path.with_suffix(".skips").open("ab") as stream:
                stream.write(f"{start} {end}\n".encode("ascii"))
                stream.flush()
                os.fsync(stream.fileno())

    def recover_fragment(self, *, last_input_frame: int | None = None) -> None:
        index = len(self.data["completed"])
        if index == len(self.data["segments"]):
            return
        path = self.fragment_path
        skips = path.with_suffix(".skips")
        if path.is_symlink() or skips.is_symlink():
            raise CheckpointError("Invalid recording work file")
        if any(
            _resolve_path(path) == _resolve_path(self.data[key]["path"])
            for key in ("media", "workspace")
        ):
            raise CheckpointError(f"Work file is a recording dependency: {path}")
        if not path.is_file():
            return
        end_offset = _complete_fragment_end(path)
        if not end_offset:
            print(
                f"[INFO] Recovery: {path.name} contains no complete fragment; retrying its range.",
                flush=True,
            )
            return
        discarded_bytes = path.stat().st_size - end_offset
        if discarded_bytes:
            with path.open("r+b") as stream:
                stream.truncate(end_offset)
        probe_result = _probe_segment(path)
        frames, _ = probe_result
        if not frames:
            return
        start, end = self.data["segments"][index]
        last = start + frames - 1
        skipped: list[int] = []
        if skips.is_file():
            previous = start - 1
            for row in skips.read_bytes().splitlines(keepends=True):
                if not row.endswith(b"\n"):
                    break
                gap_start, gap_end = map(int, row.split())
                if not previous < gap_start <= gap_end <= end:
                    raise CheckpointError("Invalid recovered frame mapping")
                # A known gap immediately after the saved prefix can also be
                # skipped. A gap beyond an unwritten good frame cannot.
                if gap_start > last + 1:
                    break
                skipped.extend(range(gap_start, gap_end + 1))
                last += gap_end - gap_start + 1
                previous = gap_end
        if last_input_frame is not None and last > last_input_frame:
            raise CheckpointError("Recovered frame range extends past the input end")
        self.finish_partial(
            path, last, skipped, keep_tail=True, probe_result=probe_result
        )
        next_index = len(self.data["completed"])
        next_frame = (
            self.data["segments"][next_index][0]
            if next_index < len(self.data["segments"])
            else "export"
        )
        print(
            f"[INFO] Recovery: kept {frames} frame(s) from {path.name}; "
            f"skipped={len(skipped)}, discarded_bytes={discarded_bytes}, next={next_frame}.",
            flush=True,
        )

    def finish_at_boundary(self, *, video_eof: bool = False) -> None:
        """Discard the unstarted tail after a manual stop at a committed boundary."""
        count = len(self.data["completed"])
        if count == 0:
            raise CheckpointError("No completed recording frames")
        updated = dict(self.data)
        updated["segments"] = self.data["segments"][:count]
        if video_eof:
            updated["full_video_end"] = updated["segments"][-1][1]
        _write_json_atomic(self.manifest, updated)
        self.data = updated

    def finalize(
        self,
        output: Path,
        fps: float,
        *,
        allow_partial: bool = False,
        overwrite: bool = True,
        progress=None,
    ) -> int:
        """Concatenate completed video segments and add the source audio once."""
        if not math.isfinite(fps) or fps <= 0:
            raise CheckpointError("Invalid source frame rate")
        # load() verifies resumed segments; commit_segment() verifies new ones.
        segments = self.data["segments"]
        completed = self.data["completed"]
        if not allow_partial and len(completed) != len(segments):
            raise CheckpointError("Cannot finalize an incomplete recording")
        for item in completed:
            if item.get("skipped_only") is True:
                continue
            streams = item["streams"]
            if len(streams) != 1 or streams[0].get("codec_type") != "video":
                raise CheckpointError("Recording segments must contain only video")
            try:
                num, den = streams[0]["r_frame_rate"].split("/")
                segment_fps = int(num) / int(den)
            except (KeyError, ValueError, ZeroDivisionError) as exc:
                raise CheckpointError("Invalid segment frame rate") from exc
            if not math.isclose(fps, segment_fps, rel_tol=1e-5):
                raise CheckpointError("Segment frame rate differs from source FPS")

        output = _resolve_path(output)
        media = _resolve_path(self.data["media"]["path"])
        workspace = _resolve_path(self.data["workspace"]["path"])
        protected = {media, workspace}
        protected.update(
            _resolve_path(self.work_directory / item["file"])
            for item in completed
            if "file" in item
        )
        if output in protected or output.is_relative_to(self.directory):
            raise CheckpointError("Output would overwrite a recording dependency")
        if not output.parent.is_dir():
            raise CheckpointError(f"Output directory does not exist: {output.parent}")

        list_path = self.directory / f".concat-{uuid.uuid4().hex}.txt"
        # A restarted export can reuse its own staging path after a crash.
        export_id = uuid.uuid5(uuid.NAMESPACE_URL, self.manifest.as_uri()).hex
        temporary = output.with_name(f".{output.stem}-{export_id}{output.suffix}")
        if temporary.is_symlink():
            raise CheckpointError(f"Invalid export staging file: {temporary}")
        # A recovery boundary inside a contiguous range does not cut the audio.
        merged_ranges: list[tuple[int, int]] = []
        for (start, end), item in zip(segments, completed):
            if merged_ranges and start == merged_ranges[-1][1] + 1:
                start, _ = merged_ranges.pop()
            for frame in item.get("skipped_frames", []):
                if start < frame:
                    merged_ranges.append((start, frame - 1))
                start = frame + 1
            if start <= end:
                merged_ranges.append((start, end))
        frame_count = sum(end - start + 1 for start, end in merged_ranges)
        if not frame_count:
            raise CheckpointError("No completed recording frames")
        audio_graph = list_path.with_suffix(".ffgraph")
        export_started = perf_counter()
        try:
            print(
                f"[INFO] Recovery: exporting {sum('file' in item for item in completed)} work file(s), "
                f"{frame_count} video frame(s), {len(merged_ranges)} audio range(s).",
                flush=True,
            )
            for key in ("media", "workspace"):
                item = self.data[key]
                self._verify_dependency(item)
            for item in completed:
                if "file" in item:
                    path = self.work_directory / item["file"]
                    if path.is_symlink():
                        raise CheckpointError(f"Segment is a symlink: {path}")
                    self._verify_file(path, item["sha256"])
            source_has_audio, audio_offset = _source_audio_timing(media)
            filter_audio = source_has_audio and len(merged_ranges) > 1
            copy_audio = (
                source_has_audio
                and not allow_partial
                and audio_offset == 0
                and merged_ranges == [(0, self.data.get("full_video_end"))]
            )
            audio_mode = (
                "full track copy"
                if copy_audio
                else (
                    "AAC with frame-aligned cuts"
                    if source_has_audio
                    else "no source audio"
                )
            )
            print(
                f"[INFO] Recovery: mux starting, video=stream copy, audio={audio_mode}.",
                flush=True,
            )
            if filter_audio:
                inputs = [f"[source{i}]" for i in range(len(merged_ranges))]
                outputs = [f"[cut{i}]" for i in range(len(merged_ranges))]
                # Fill timeline gaps before splitting so a range entirely
                # before the first audio packet still contributes silence.
                lines = [
                    f"[1:a:0]aresample=async=1:first_pts=0,apad,asplit={len(inputs)}{''.join(inputs)}"
                ]
                for (start, end), source, cut in zip(merged_ranges, inputs, outputs):
                    start_time = audio_offset + start / fps
                    end_time = audio_offset + (end + 1) / fps
                    lines.append(
                        f"{source}atrim=start={start_time:.12f}:end={end_time:.12f},"
                        f"asetpts=PTS-STARTPTS{cut}"
                    )
                lines.append(
                    f"{''.join(outputs)}concat=n={len(outputs)}:v=0:a=1[audio]"
                )
                audio_graph.write_text(";\n".join(lines), encoding="ascii")
            with list_path.open("x", encoding="utf-8", newline="\n") as stream:
                for (start, end), item in zip(segments, completed):
                    if item.get("skipped_only") is True:
                        continue
                    path = (self.work_directory / item["file"]).as_posix()
                    escaped_path = path.replace("'", "'\\''")
                    stream.write(f"file '{escaped_path}'\n")
                    written = end - start + 1 - len(item.get("skipped_frames", []))
                    stream.write(f"duration {written / fps:.12f}\n")
                stream.flush()
                os.fsync(stream.fileno())

            args = [
                "ffmpeg",
                "-hide_banner",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                *(
                    []
                    if not source_has_audio or filter_audio or copy_audio
                    else [
                        "-ss",
                        str(audio_offset + merged_ranges[0][0] / fps),
                        "-t",
                        str(frame_count / fps),
                    ]
                ),
                *(
                    ["-vn", *_source_input_options(media), "-i", str(media)]
                    if source_has_audio
                    else []
                ),
                *(["-/filter_complex", str(audio_graph)] if filter_audio else []),
                "-map",
                "0:v:0",
                *(
                    ["-map", "[audio]" if filter_audio else "1:a:0"]
                    if source_has_audio
                    else []
                ),
                "-c:v",
                "copy",
                "-c:a",
                "copy" if copy_audio else "aac",
                "-y",
                str(temporary),
            ]
            mux_started = perf_counter()
            result = _run_mux(args, progress)
            if (
                result.returncode
                and "ignore_chapters" in result.stderr.lower()
                and (stripped := _strip_ignore_chapters(args)) is not None
            ):
                args = stripped
                result = _run_mux(args, progress)
            if (
                result.returncode
                and filter_audio
                and "unrecognized option" in result.stderr.lower()
            ):
                # "-/filter_complex" needs FFmpeg 7.0; its predecessor is gone
                # from recent versions.
                args[args.index("-/filter_complex")] = "-filter_complex_script"
                result = _run_mux(args, progress)
            if (
                result.returncode
                and "-ignore_chapters" in args
                and "option ignore_chapters not found" in result.stderr.lower()
            ):
                # The source may have an MP4 extension but use a different demuxer.
                option = args.index("-ignore_chapters")
                del args[option : option + 2]
                result = _run_mux(args, progress)
            mux_error = result.stderr.lower()
            if (
                result.returncode
                and copy_audio
                and any(
                    "stream #1" in line
                    and "codec not currently supported in container" in line
                    for line in mux_error.splitlines()
                )
            ):
                print(
                    "[WARN] Recovery: could not copy source audio; encoding the full track as AAC.",
                    flush=True,
                )
                audio_mode = "full track AAC"
                args[args.index("-c:a") + 1] = "aac"
                result = _run_mux(args, progress)
            result.check_returncode()
            if result.stderr.strip():
                raise CheckpointError(f"FFmpeg reported errors: {result.stderr}")
            print(
                f"[INFO] Recovery: mux finished in {perf_counter() - mux_started:.2f}s; checking output frame count.",
                flush=True,
            )
            output_frames, output_streams = _probe_segment(temporary, finalized=True)
            if output_frames != frame_count:
                raise CheckpointError(
                    f"Final output has {output_frames} frames, expected {frame_count}"
                )
            if source_has_audio and not any(
                stream.get("codec_type") == "audio" for stream in output_streams
            ):
                raise CheckpointError("Final output is missing the source audio")
            if overwrite:
                os.replace(temporary, output)
            elif os.name == "nt":
                os.rename(temporary, output)
            else:
                # Both files are in the same directory. Linking fails if a
                # different export has published to this destination first.
                os.link(temporary, output)
            print(
                f"[INFO] Recovery: export verified and published in {perf_counter() - export_started:.2f}s, "
                f"video frames={output_frames}/{frame_count}, audio={audio_mode}, output={output}",
                flush=True,
            )
            return output_frames
        except subprocess.CalledProcessError as exc:
            raise CheckpointError(f"FFmpeg failed: {exc.stderr}") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise CheckpointError(f"Could not finalize recording: {exc}") from exc
        finally:
            for path in (list_path, temporary, audio_graph):
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    print(
                        f"[WARN] Recovery: could not remove {path}: {exc}", flush=True
                    )
