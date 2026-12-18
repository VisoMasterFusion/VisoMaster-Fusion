"""Export saved recording fragments with their frame-aligned source audio."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from app.processors.video_utils.recording_checkpoint import (  # noqa: E402
    CheckpointError,
    RecordingCheckpoint,
)


def find_checkpoint(value: str) -> Path:
    if re.fullmatch(r"[a-fA-F0-9]{32}", value):
        recovery_root = REPO_ROOT / "temp_files" / "recording_recovery"
        matches = list(recovery_root.glob(f"*/{value.lower()}.json"))
        if len(matches) != 1:
            raise CheckpointError(
                f"Found {len(matches)} checkpoints for {value}. Supply the full JSON path."
            )
        return matches[0]
    return Path(value).resolve(strict=True)


def export_checkpoint(manifest: Path, output_directory: Path) -> None:
    from app.helpers.miscellaneous import get_output_file_path

    if not output_directory.is_dir():
        raise CheckpointError(f"Output directory does not exist: {output_directory}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    output = Path(get_output_file_path(data["media"]["path"], str(output_directory)))
    if output.exists() or output.is_symlink():
        raise CheckpointError(f"Output already exists: {output}")
    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise CheckpointError(f"{executable} was not found on PATH.")

    work_directory = Path(data["work_directory"])
    # Loading a checkpoint can truncate the unfinished fragment and update the JSON.
    with TemporaryDirectory(dir=work_directory, prefix=".export-") as scratch:
        scratch_directory = Path(scratch)
        for path in work_directory.glob(f"recovery-{manifest.stem}-*"):
            if path.suffix in {".mp4", ".skips"}:
                if path.is_symlink():
                    raise CheckpointError(f"Recording work file is a symlink: {path}")
                shutil.copyfile(path, scratch_directory / path.name)

        data["work_directory"] = str(scratch_directory)
        manifest_copy = scratch_directory / manifest.name
        manifest_copy.write_text(json.dumps(data), encoding="utf-8")
        checkpoint = RecordingCheckpoint.load(manifest_copy)
        completed = checkpoint.data["completed"]
        segments = checkpoint.data["segments"]
        first_video_part = next((part for part in completed if "file" in part), None)
        if first_video_part is None:
            raise CheckpointError("No recoverable video frames.")

        fps = float(Fraction(first_video_part["streams"][0]["r_frame_rate"]))
        partial = len(completed) < len(segments)
        skipped = sum(len(part.get("skipped_frames", ())) for part in completed)
        print(f"Output FPS: {fps:g}. Recorded skips: {skipped}.", flush=True)
        if partial:
            next_frame = segments[len(completed)][0]
            print(
                f"Exporting saved frames only. Next unsaved frame: {next_frame}.",
                flush=True,
            )
        checkpoint.finalize(output, fps, allow_partial=partial, overwrite=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", help="path to the checkpoint JSON, or its 32-character ID"
    )
    parser.add_argument(
        "output_directory", type=Path, help="existing directory for the VM-named MP4"
    )
    args = parser.parse_args()
    try:
        manifest = find_checkpoint(args.checkpoint)
        export_checkpoint(manifest, args.output_directory.resolve())
    except (
        CheckpointError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
    ) as error:
        parser.exit(1, f"Export failed: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
