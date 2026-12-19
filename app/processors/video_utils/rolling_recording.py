"""Write one recoverable continuous recording attempt."""

from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

from app.processors.video_utils.recording_checkpoint import (
    CheckpointError,
    RecordingCheckpoint,
)


class RollingRecording:
    def __init__(
        self,
        checkpoint: RecordingCheckpoint,
        encoder: Any,
        width: int,
        height: int,
        fps: float,
        control: Mapping[str, Any],
        gpu_id: int | None,
    ):
        self.checkpoint = checkpoint
        self.encoder = encoder
        self.width = width
        self.height = height
        self.fps = fps
        self.control = control
        self.gpu_id = gpu_id
        self.current_path: Path | None = None
        self._last_frame: int | None = None
        self._started_at = 0.0
        self._skipped_frames: list[int] = []

    @property
    def next_frame(self) -> int | None:
        index = len(self.checkpoint.data["completed"])
        segments = self.checkpoint.data["segments"]
        return segments[index][0] if index < len(segments) else None

    @property
    def completed_frames(self) -> int:
        count = len(self.checkpoint.data["completed"])
        return sum(
            end - start + 1 - len(item.get("skipped_frames", []))
            for (start, end), item in zip(
                self.checkpoint.data["segments"][:count],
                self.checkpoint.data["completed"],
            )
        )

    def start(self) -> bool:
        index = len(self.checkpoint.data["completed"])
        if index >= len(self.checkpoint.data["segments"]):
            self.current_path = None
            return False
        path = self.checkpoint.prepare_work_file()
        self._started_at = perf_counter()
        self.current_path = path
        self._last_frame = self.checkpoint.data["segments"][index][0] - 1
        self._skipped_frames = []
        if not self.encoder.start_process(
            output_filename=str(path),
            frame_width=self.width,
            frame_height=self.height,
            fps=self.fps,
            control=self.control,
            is_segment=False,
            media_path=self.checkpoint.data["media"]["path"],
            gpu_id=self.gpu_id,
            fragmented=True,
        ):
            raise CheckpointError(f"Failed to start encoder for {path}")
        return True

    def write(self, frame: Any, frame_number: int) -> None:
        index = len(self.checkpoint.data["completed"])
        segments = self.checkpoint.data["segments"]
        if index >= len(segments) or self.current_path is None:
            raise CheckpointError("No recording segment is active")
        start, end = segments[index]
        if self._last_frame is None:
            raise CheckpointError("Recording segment session is not initialized")
        expected = self._last_frame + 1
        if frame_number < expected:
            raise CheckpointError(
                f"Expected recording frame {expected}, received {frame_number}"
            )
        if frame_number >= end:
            # Leave an uncommitted tail until the input reaches EOF.
            self.checkpoint.extend_final_range(frame_number + 256)
        if frame_number > expected:
            self.checkpoint.record_gap(expected, frame_number - 1)
            self._skipped_frames.extend(range(expected, frame_number))
        if not self.encoder.write_frame(frame):
            raise CheckpointError(f"Encoder failed to write frame {frame_number}")
        if expected == start:
            print(
                f"[INFO] Recording: first frame submitted to encoder, output frame={frame_number}, "
                f"elapsed since encoder start={perf_counter() - self._started_at:.2f}s.",
                flush=True,
            )
        self._last_frame = frame_number

    def finish_partial(
        self, *, video_end: int | None = None, keep_tail: bool = False
    ) -> None:
        """Close and validate the recording up to the last written frame."""
        if self.current_path is None:
            if self.next_frame is not None:
                raise CheckpointError("No recording segment is active")
            return
        path = self.current_path
        if self.encoder.frames_written:
            self.encoder.close_process()
            if self._last_frame is None:
                raise CheckpointError("Recording segment session is not initialized")
            self.checkpoint.finish_partial(
                path,
                self._last_frame,
                self._skipped_frames,
                keep_tail=keep_tail,
                video_eof=video_end == self._last_frame,
            )
        else:
            self.encoder.close_process(abort=True)
            if not keep_tail:
                self.checkpoint.finish_at_boundary(
                    video_eof=video_end == self._last_frame
                )
        self.current_path = None
