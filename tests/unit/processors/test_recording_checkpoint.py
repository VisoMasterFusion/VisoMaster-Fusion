import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.processors.video_utils.recording_checkpoint import (
    CheckpointError,
    RecordingCheckpoint,
    _complete_fragment_end,
    _probe_segment,
    _run_mux,
    probe_capped_video_timing,
)
from app.processors.video_processor import VideoProcessor
from app.processors.video_utils import recovery_bridge
from app.processors.video_utils.rolling_recording import RollingRecording


def test_mux_reports_advancing_progress_and_terminates_if_stalled(monkeypatch):
    popen = subprocess.Popen
    progress = MagicMock()

    def start(_command, **kwargs):
        return popen(
            [
                sys.executable,
                "-u",
                "-c",
                "print('out_time_us=1000000'); import time; time.sleep(60)",
            ],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", start)
    with pytest.raises(CheckpointError, match="made no progress"):
        _run_mux(["ffmpeg"], progress, idle_timeout=2)

    progress.assert_called_once_with()


def _create_checkpoint(directory, media, workspace, segments, **options):
    return RecordingCheckpoint.create(
        directory / "checkpoint.json",
        media,
        workspace,
        segments,
        work_directory=directory,
        **options,
    )


def _part(checkpoint, index):
    return (
        checkpoint.work_directory
        / f"recovery-{checkpoint.manifest.stem}-{index:06d}.mp4"
    )


def test_checkpoint_creation_reuses_verified_source_identity(tmp_path, monkeypatch):
    from app.processors.video_utils import recording_checkpoint as module

    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    media.write_bytes(b"source")
    workspace.write_text("{}", encoding="utf-8")
    original_hash = module._file_hash
    verified = [module._source_identity(media.resolve())]

    def hash_workspace_only(path):
        assert path == workspace
        return original_hash(path)

    monkeypatch.setattr(module, "_file_hash", hash_workspace_only)
    fingerprint = MagicMock(side_effect=AssertionError("Source already verified"))
    monkeypatch.setattr(module, "_source_fingerprint", fingerprint)
    checkpoint = _create_checkpoint(
        tmp_path / "recording",
        media,
        workspace,
        [(0, 3)],
        verified_dependencies=verified,
    )
    assert checkpoint.data["media"] == verified[0]


@pytest.fixture
def checkpoint(tmp_path):
    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    media.write_bytes(b"source")
    workspace.write_text("{}", encoding="utf-8")
    return _create_checkpoint(
        tmp_path / "recording", media, workspace, [(0, 3), (4, 7)]
    )


def _make_segment(path: Path, frames: int, size: str = "32x32") -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={size}:rate=5",
            "-frames:v",
            str(frames),
            "-c:v",
            "mpeg4",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def test_finalized_probe_without_sample_index_counts_packets(monkeypatch, tmp_path):
    commands = []

    def run(args, **kwargs):
        commands.append(args)
        count = {"nb_read_packets": "12"} if "-count_packets" in args else {}
        return SimpleNamespace(
            stderr="",
            stdout=json.dumps({"streams": [{"codec_type": "video", **count}]}),
        )

    monkeypatch.setattr(subprocess, "run", run)
    assert _probe_segment(tmp_path / "output.mp4", finalized=True) == (
        12,
        [{"codec_type": "video"}],
    )
    assert len(commands) == 2
    assert "-count_packets" not in commands[0]
    assert "-count_packets" in commands[1]
    assert all("-count_frames" not in args for args in commands)


def test_commits_only_valid_finalized_segments_and_reloads(checkpoint, monkeypatch):
    first = _part(checkpoint, 0)
    second = _part(checkpoint, 1)
    _make_segment(first, 4)
    _make_segment(second, 4)

    checkpoint.commit_segment(first)
    checkpoint.commit_segment(second)

    probe = MagicMock(side_effect=AssertionError("Re-probed a committed segment"))
    monkeypatch.setattr(
        "app.processors.video_utils.recording_checkpoint._probe_segment", probe
    )
    loaded = RecordingCheckpoint.load(checkpoint.manifest)
    assert [item["file"] for item in loaded.data["completed"]] == [
        first.name,
        second.name,
    ]
    assert [item["frames"] for item in loaded.data["completed"]] == [4, 4]
    probe.assert_not_called()

    # A manifest written before frame counts were persisted needs one probe.
    loaded.data["completed"][0].pop("frames")
    checkpoint.manifest.write_text(json.dumps(loaded.data), encoding="utf-8")
    probe.side_effect = _probe_segment
    RecordingCheckpoint.load(checkpoint.manifest)
    RecordingCheckpoint.load(checkpoint.manifest)
    probe.assert_called_once_with(first)


def test_recovers_complete_fragments_and_maps_skipped_frames(checkpoint):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required")
    directory = checkpoint.directory.parent / "interrupted"
    journal = _create_checkpoint(
        directory,
        Path(checkpoint.data["media"]["path"]),
        Path(checkpoint.data["workspace"]["path"]),
        [(10, 25)],
    )
    path = journal.prepare_work_file()
    journal.record_gap(10, 11)
    journal.record_gap(13, 13)
    journal.record_gap(17, 18)
    journal.record_gap(20, 20)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32:rate=5",
            "-frames:v",
            "6",
            "-c:v",
            "mpeg4",
            "-g",
            "2",
            "-movflags",
            "+empty_moov+default_base_moof+frag_keyframe",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    complete_bytes = path.read_bytes()
    # Leave the last fragment's mdat incomplete, without a file trailer.
    trailer = complete_bytes.index(b"mfra") - 4
    path.write_bytes(complete_bytes[: trailer - 1])

    with pytest.raises(CheckpointError, match="extends past the input end"):
        journal.recover_fragment(last_input_frame=17)
    assert not journal.data["completed"]

    resumed = RecordingCheckpoint.load(journal.manifest)
    assert resumed.data["segments"] == [[10, 18], [19, 25]]
    assert resumed.data["completed"][0]["skipped_frames"] == [10, 11, 13, 17, 18]
    assert len(_video_hashes(path)) == 4
    assert RecordingCheckpoint.load(journal.manifest).data == resumed.data
    assert resumed.prepare_work_file() != path


def test_shared_work_directory_keeps_recordings_isolated(checkpoint, tmp_path):
    work = tmp_path / "temp_files" / "default"
    first_manifest = tmp_path / "journals" / "first.json"
    second_manifest = first_manifest.with_name("second.json")
    media = Path(checkpoint.data["media"]["path"])
    workspace = Path(checkpoint.data["workspace"]["path"])
    first = RecordingCheckpoint.create(
        first_manifest, media, workspace, [(0, 3)], work_directory=work
    )
    second = RecordingCheckpoint.create(
        second_manifest, media, workspace, [(0, 3)], work_directory=work
    )
    first_file = first.prepare_work_file()
    second_file = second.prepare_work_file()
    first_file.write_bytes(b"first")
    second_file.write_bytes(b"second")
    first.record_gap(0, 0)

    assert first_file.parent == second_file.parent == work
    assert RecordingCheckpoint.load(first_manifest).fragment_path == first_file
    RecordingCheckpoint.load(first_manifest).discard_work_files()
    assert not first_file.exists()
    assert not first_file.with_suffix(".skips").exists()
    assert second_file.read_bytes() == b"second"
    assert set(first_manifest.parent.iterdir()) == {first_manifest, second_manifest}


def test_selected_recording_preserves_ranges_and_reuses_committed_files(
    checkpoint,
    monkeypatch,
):
    monkeypatch.setattr(recovery_bridge, "update_recording", lambda _state: None)
    monkeypatch.chdir(checkpoint.directory.parent)
    ranges = [(0, 4), (20, 23), (30, 34)]
    state = {
        "checkpoint_path": str(
            checkpoint.directory.parent / "session" / "selected.json"
        ),
        "snapshot": checkpoint.data["workspace"],
    }
    vp = SimpleNamespace(
        segments_to_process=ranges,
        fps=5,
        max_frame_number=34,
        media_path=checkpoint.data["media"]["path"],
    )
    VideoProcessor._prepare_selected_segment_checkpoint(vp, state)
    assert vp.segments_to_process == ranges
    path = vp.segment_checkpoint.prepare_work_file()
    assert path.parent == Path.cwd() / "temp_files" / "segments"
    _make_segment(path, 4)
    vp.segment_checkpoint.commit_segment(path, skipped_frames=[2])
    vp.segment_checkpoint.commit_skipped_segment()

    vp.segments_to_process = ranges
    VideoProcessor._prepare_selected_segment_checkpoint(vp, state)
    assert vp.current_segment_index + 1 == 2
    assert vp.temp_segment_files == [str(path)]
    assert vp.segment_checkpoint.data["completed"][0]["skipped_frames"] == [2]
    assert vp.segment_checkpoint.data["completed"][1]["skipped_only"]
    next_path = vp.segment_checkpoint.prepare_work_file()
    _make_segment(next_path, 5)
    vp.segment_checkpoint.commit_segment(next_path)


def test_incomplete_segment_does_not_advance_checkpoint(checkpoint):
    first = _part(checkpoint, 0)
    _make_segment(first, 3)

    with pytest.raises(CheckpointError, match="3 frames, expected 4"):
        checkpoint.commit_segment(first)

    assert RecordingCheckpoint.load(checkpoint.manifest).data["completed"] == []


def test_invalid_partial_segment_does_not_change_checkpoint(checkpoint):
    first = _part(checkpoint, 0)
    _make_segment(first, 2)
    with pytest.raises(CheckpointError, match="2 frames, expected 3"):
        checkpoint.finish_partial(first, 2)
    restored = RecordingCheckpoint.load(checkpoint.manifest)
    assert restored.data["segments"] == [[0, 3], [4, 7]]
    assert restored.data["completed"] == []


def test_changed_segment_or_workspace_is_rejected(checkpoint):
    first = _part(checkpoint, 0)
    _make_segment(first, 4)
    checkpoint.commit_segment(first)
    first.write_bytes(b"damaged")
    with pytest.raises(CheckpointError):
        RecordingCheckpoint.load(checkpoint.manifest)

    Path(checkpoint.data["workspace"]["path"]).write_text('{"changed": true}')
    with pytest.raises(CheckpointError, match="workspace changed"):
        RecordingCheckpoint.load(checkpoint.manifest)


def test_failed_atomic_replace_does_not_advance_checkpoint(checkpoint, monkeypatch):
    first = _part(checkpoint, 0)
    _make_segment(first, 4)

    def fail_replace(*args):
        raise OSError("disk failure")

    monkeypatch.setattr(
        "app.processors.video_utils.recording_checkpoint.os.replace", fail_replace
    )
    with pytest.raises(OSError, match="disk failure"):
        checkpoint.commit_segment(first)
    manifest = json.loads((checkpoint.manifest).read_text())
    assert manifest["completed"] == []
    assert checkpoint.data["completed"] == []
    assert not list(checkpoint.directory.glob("*.tmp"))


def test_refuses_foreign_and_duplicate_segment(checkpoint, tmp_path):
    foreign = tmp_path / "foreign.mp4"
    _make_segment(foreign, 4)
    with pytest.raises(CheckpointError, match="inside"):
        checkpoint.commit_segment(foreign)

    first = _part(checkpoint, 0)
    _make_segment(first, 4)
    checkpoint.commit_segment(first)
    with pytest.raises(CheckpointError, match="already committed"):
        checkpoint.commit_segment(first)


def test_incompatible_segments_are_not_committed(checkpoint):
    first = _part(checkpoint, 0)
    second = _part(checkpoint, 1)
    _make_segment(first, 4)
    _make_segment(second, 4, size="64x32")
    checkpoint.commit_segment(first)
    with pytest.raises(CheckpointError, match="incompatible"):
        checkpoint.commit_segment(second)
    assert len(RecordingCheckpoint.load(checkpoint.manifest).data["completed"]) == 1


def test_rejects_noncontiguous_segment_plan(tmp_path):
    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    media.write_bytes(b"source")
    workspace.write_text("{}", encoding="utf-8")
    with pytest.raises(CheckpointError, match="contiguous"):
        _create_checkpoint(tmp_path / "recording", media, workspace, [(0, 3), (5, 7)])


def test_duplicate_completed_segment_in_manifest_is_rejected(checkpoint):
    first = _part(checkpoint, 0)
    _make_segment(first, 4)
    checkpoint.commit_segment(first)
    manifest_path = checkpoint.manifest
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["completed"].append(data["completed"][0])
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointError, match="duplicate"):
        RecordingCheckpoint.load(checkpoint.manifest)


def _video_hashes(path: Path) -> list[str]:
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "framemd5",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        line.rsplit(",", 1)[-1].strip()
        for line in result.stdout.splitlines()
        if line and not line.startswith("#")
    ]


@pytest.mark.parametrize("selected", [False, True])
def test_finalize_rebuilds_audio_when_checkpoint_has_skipped_frames(tmp_path, selected):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32:rate=5:duration=1.6",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*(200*t+150*t*t)):s=48000",
            "-t",
            "1.6",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-y",
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    checkpoint = _create_checkpoint(
        tmp_path / "parts",
        media,
        workspace,
        [(0, 2), (5, 7)] if selected else [(0, 3), (4, 7)],
        selected_ranges=selected,
    )
    first, second = (
        _part(checkpoint, 0),
        _part(checkpoint, 1),
    )
    _make_segment(first, 2 if selected else 3)
    _make_segment(second, 2 if selected else 3)
    expected = _video_hashes(first) + _video_hashes(second)
    checkpoint.commit_segment(first, [2])
    checkpoint.commit_segment(second, [5])
    output = tmp_path / "output.mp4"

    checkpoint.finalize(output, 5)

    assert _video_hashes(output) == expected
    audio_duration = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=duration",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    kept = [0, 1, 6, 7] if selected else [0, 1, 3, 4, 6, 7]
    assert float(audio_duration) == pytest.approx(len(kept) / 5, abs=0.002)

    def audio_samples(path):
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_s16le",
                "-f",
                "s16le",
                "-",
            ]
        )
        return np.frombuffer(raw, dtype="<i2")

    source_samples = audio_samples(media)
    exported_samples = audio_samples(output)
    samples_per_frame = 48000 // 5
    for output_frame, source_frame in enumerate(kept):
        source_start = source_frame * samples_per_frame
        output_start = output_frame * samples_per_frame
        source_slice = source_samples[
            source_start + 1024 : source_start + samples_per_frame - 1024
        ]
        output_slice = exported_samples[
            output_start + 1024 : output_start + samples_per_frame - 1024
        ]
        assert np.corrcoef(source_slice, output_slice)[0, 1] > 0.98


def test_finalize_partial_recording_preserves_written_frames_and_audio(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32:rate=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "2",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-y",
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    checkpoint = _create_checkpoint(
        tmp_path / "parts",
        media,
        workspace,
        [(0, 3), (4, 9)],
        full_video_end=9,
    )
    first = _part(checkpoint, 0)
    partial = _part(checkpoint, 1)
    _make_segment(first, 4)
    _make_segment(partial, 2)
    expected_hashes = _video_hashes(first) + _video_hashes(partial)
    checkpoint.commit_segment(first)
    checkpoint.finish_partial(partial, 5)
    output = tmp_path / "output.mp4"

    RecordingCheckpoint.load(checkpoint.manifest).finalize(output, 5)

    assert _video_hashes(output) == expected_hashes
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=duration",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert float(probe.stdout.strip()) == pytest.approx(1.2, abs=0.002)


def test_finalize_preserves_frames_and_adds_audio(tmp_path, capsys):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32:rate=5:duration=1.6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.733",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-y",
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    directory = tmp_path / "recording's parts"
    checkpoint = _create_checkpoint(
        directory,
        media,
        workspace,
        [(0, 3), (4, 7)],
        full_video_end=7,
    )
    first = _part(checkpoint, 0)
    second = _part(checkpoint, 1)
    _make_segment(first, 4)
    _make_segment(second, 4)
    checkpoint.commit_segment(first)
    checkpoint.commit_segment(second)
    output = tmp_path / "output.mp4"
    output.write_bytes(b"old output")

    checkpoint.finalize(output, 5)

    assert _video_hashes(output) == _video_hashes(first) + _video_hashes(second)

    def audio_packet_hashes(path):
        return subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_packets",
                "-show_data_hash",
                "sha256",
                "-show_entries",
                "packet=data_hash",
                "-of",
                "json",
                str(path),
            ]
        )

    assert audio_packet_hashes(output) == audio_packet_hashes(media)
    checkpoint.discard_work_files()
    log = capsys.readouterr().out
    assert "video=stream copy, audio=full track copy" in log
    assert "video frames=8/8" in log
    assert "work file cleanup finished, removed=2, failed=0" in log


def test_failed_finalization_preserves_existing_output(checkpoint, tmp_path):
    first = _part(checkpoint, 0)
    second = _part(checkpoint, 1)
    _make_segment(first, 4)
    _make_segment(second, 4)
    checkpoint.commit_segment(first)
    checkpoint.commit_segment(second)
    output = tmp_path / "output.mp4"
    output.write_bytes(b"old output")

    with pytest.raises(CheckpointError):
        checkpoint.finalize(output, 5)
    assert output.read_bytes() == b"old output"
    assert list(tmp_path.glob(".output-*.mp4")) == []
    assert list(checkpoint.directory.glob(".concat-*")) == []
    assert first.is_file() and second.is_file()


@pytest.mark.parametrize(
    ("error", "codecs"),
    [
        ("No space left on device", ["copy"]),
        (
            "Could not find tag for codec in stream #1, codec not currently supported in container",
            ["copy", "aac"],
        ),
    ],
)
def test_full_audio_export_retries_only_incompatible_audio(
    checkpoint,
    tmp_path,
    monkeypatch,
    error,
    codecs,
):
    from app.processors.video_utils import recording_checkpoint as module

    for index in range(2):
        part = _part(checkpoint, index)
        _make_segment(part, 4)
        checkpoint.commit_segment(part)
    checkpoint.data["full_video_end"] = 7
    monkeypatch.setattr(module, "_source_audio_timing", lambda _path: (True, 0.0))
    mux_calls = []

    def mux_failure(args, _progress):
        mux_calls.append(args[args.index("-c:a") + 1])
        return subprocess.CompletedProcess(args, 1, stderr=error)

    monkeypatch.setattr(module, "_run_mux", mux_failure)
    with pytest.raises(CheckpointError, match=error):
        checkpoint.finalize(tmp_path / "output.mp4", 5)
    assert mux_calls == codecs


@pytest.mark.parametrize(
    ("error", "options"),
    [
        (
            "Unrecognized option '/filter_complex'.",
            ["-/filter_complex", "-filter_complex_script"],
        ),
        ("No space left on device", ["-/filter_complex"]),
    ],
)
def test_audio_cuts_support_ffmpeg_versions_before_7(
    checkpoint, tmp_path, monkeypatch, error, options
):
    from app.processors.video_utils import recording_checkpoint as module

    for index in range(2):
        part = _part(checkpoint, index)
        _make_segment(part, 3)
        checkpoint.commit_segment(part, [index * 4 + 1])
    monkeypatch.setattr(module, "_source_audio_timing", lambda _path: (True, 0.0))
    used = []

    def mux_failure(args, _progress):
        used.extend(arg for arg in args if "filter_complex" in arg)
        return subprocess.CompletedProcess(args, 1, stderr=error)

    monkeypatch.setattr(module, "_run_mux", mux_failure)
    with pytest.raises(CheckpointError, match=re.escape(error)):
        checkpoint.finalize(tmp_path / "output.mp4", 5)
    assert used == options


@pytest.mark.parametrize("filter_first", [True, False])
def test_mux_retries_unsupported_options_in_either_order(
    checkpoint, tmp_path, monkeypatch, filter_first
):
    from app.processors.video_utils import recording_checkpoint as module

    for index in range(2):
        part = _part(checkpoint, index)
        _make_segment(part, 3)
        checkpoint.commit_segment(part, [index * 4 + 1])
    monkeypatch.setattr(module, "_source_audio_timing", lambda _path: (True, 0.0))
    monkeypatch.setattr(
        module, "_source_input_options", lambda _: ["-ignore_chapters", "1"]
    )
    calls = []

    def mux(args, _progress):
        has_filter = "-/filter_complex" in args
        has_chapters = "-ignore_chapters" in args
        calls.append((has_filter, has_chapters))
        if len(calls) > 3:
            pytest.fail("unexpected additional retry")
        if has_filter and (filter_first or not has_chapters):
            error = "Unrecognized option '/filter_complex'."
        elif has_chapters:
            error = "Option ignore_chapters not found."
        else:
            error = "mock stop after both retries"
        return subprocess.CompletedProcess(args, 1, stderr=error)

    monkeypatch.setattr(module, "_run_mux", mux)
    with pytest.raises(CheckpointError, match="mock stop after both retries"):
        checkpoint.finalize(tmp_path / "output.mp4", 5)
    assert calls == [(True, True), (not filter_first, filter_first), (False, False)]


def test_skipped_frame_preserves_delayed_source_audio(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    work = tmp_path / "recovery"
    work.mkdir()
    workspace = work / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=64x64:r=10:d=1",
            "-itsoffset",
            "0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.6",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    checkpoint = _create_checkpoint(work, source, workspace, [[0, 9]])
    fragment = checkpoint.prepare_work_file()
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=64x64:r=10:d=0.9",
            "-c:v",
            "mpeg4",
            "-g",
            "3",
            "-movflags",
            "+empty_moov+default_base_moof+frag_keyframe",
            str(fragment),
        ],
        check=True,
    )
    checkpoint.commit_segment(fragment, [2])

    assert checkpoint.finalize(output, 10) == 9
    audio = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(output),
            "-map",
            "0:a:0",
            "-af",
            "silencedetect=n=-45dB:d=0.05",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    onset = re.search(r"silence_end: ([\d.]+)", audio.stderr)
    assert onset is not None
    assert float(onset[1]) == pytest.approx(0.3, abs=0.04)


def test_finalize_video_without_audio(tmp_path):
    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    _make_segment(media, 8)
    workspace.write_text("{}", encoding="utf-8")
    checkpoint = _create_checkpoint(
        tmp_path / "parts", media, workspace, [(0, 3), (4, 7)]
    )
    for index in range(2):
        segment = _part(checkpoint, index)
        _make_segment(segment, 4)
        checkpoint.commit_segment(segment)
    output = tmp_path / "output.mp4"
    checkpoint.finalize(output, 5, overwrite=False)
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not json.loads(result.stdout)["streams"]
    assert len(_video_hashes(output)) == 8
    original_output = output.read_bytes()
    with pytest.raises(CheckpointError, match="Could not finalize recording"):
        checkpoint.finalize(output, 5, overwrite=False)
    assert output.read_bytes() == original_output


def test_finalize_refuses_to_overwrite_source(tmp_path):
    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    _make_segment(media, 4)
    workspace.write_text("{}", encoding="utf-8")
    checkpoint = _create_checkpoint(tmp_path / "parts", media, workspace, [(0, 3)])
    segment = _part(checkpoint, 0)
    _make_segment(segment, 4)
    checkpoint.commit_segment(segment)
    original = media.read_bytes()
    with pytest.raises(CheckpointError, match="overwrite"):
        checkpoint.finalize(media, 5)
    assert media.read_bytes() == original
    with pytest.raises(CheckpointError, match="overwrite"):
        checkpoint.finalize(checkpoint.manifest, 5)


@pytest.mark.parametrize("video_offset", [0.0, 0.4])
def test_finalize_uses_original_audio_offset(tmp_path, video_offset):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    media = tmp_path / "source.mp4"
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-itsoffset",
            str(video_offset),
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=32x32:rate=5:duration={1.6 if video_offset else 2.4}",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*(200*t+150*t*t)):s=48000:d=2.4",
            "-t",
            "2.4",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-y",
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    expected_frames, actual_offset = probe_capped_video_timing(media, 2.5)
    assert expected_frames == (4 if video_offset else 6)
    assert actual_offset == pytest.approx(video_offset)
    checkpoint = _create_checkpoint(
        tmp_path / "parts",
        media,
        workspace,
        [(0, 3), (4, 7)] if video_offset else [(4, 7), (8, 11)],
        full_video_end=7 if video_offset else None,
    )
    for index in range(2):
        segment = _part(checkpoint, index)
        _make_segment(segment, 4)
        checkpoint.commit_segment(segment)
    output = tmp_path / "output.mp4"
    checkpoint.finalize(output, 5)

    def decode_audio(path: Path, start: float) -> np.ndarray:
        result = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                str(start),
                "-i",
                str(path),
                "-t",
                "1.5",
                "-map",
                "0:a:0",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-",
            ],
            check=True,
            capture_output=True,
        )
        return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32)

    expected = decode_audio(media, video_offset or 0.8)
    actual = decode_audio(output, 0)
    count = min(len(expected), len(actual))
    assert count >= 70000
    assert np.corrcoef(expected[:count], actual[:count])[0, 1] > 0.95


class RecordingEncoderStub:
    def __init__(self):
        self.frames_written = 0
        self.output = None

    def start_process(self, output_filename, **_kwargs):
        self.output = output_filename
        self.frames_written = 0
        return True

    def write_frame(self, _frame):
        self.frames_written += 1
        return True

    def close_process(self, *, abort=False):
        if abort:
            return
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=32x32:rate=5",
                "-frames:v",
                str(self.frames_written),
                "-c:v",
                "mpeg4",
                "-y",
                self.output,
            ],
            check=True,
            capture_output=True,
        )


@pytest.fixture
def recording(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    media = tmp_path / "source.mp4"
    media.write_bytes(b"source")
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    checkpoint = _create_checkpoint(tmp_path / "parts", media, workspace, [(2, 9)])
    return RollingRecording(checkpoint, RecordingEncoderStub(), 32, 32, 5, {}, None)


def test_tracks_skipped_frame_and_validates_shorter_output(recording):
    recording.start()
    recording.write(None, 2)
    recording.write(None, 4)
    for frame in range(5, 10):
        recording.write(None, frame)
    recording.finish_partial(video_end=9)
    assert recording.completed_frames == 7
    assert recording.checkpoint.data["completed"][0]["skipped_frames"] == [3]
    assert RecordingCheckpoint.load(recording.checkpoint.manifest).data["completed"][0][
        "skipped_frames"
    ] == [3]


def test_manual_stop_commits_only_written_partial_segment(recording):
    recording.start()
    for frame in range(2, 8):
        recording.write(None, frame)
    recording.finish_partial()

    checkpoint = RecordingCheckpoint.load(recording.checkpoint.manifest)
    assert checkpoint.data["segments"] == [[2, 7]]
    assert len(checkpoint.data["completed"]) == 1
    assert recording.next_frame is None


def test_normal_completion_closes_the_single_work_file(recording):
    recording.start()
    for frame in range(2, 10):
        recording.write(None, frame)
    recording.finish_partial()

    checkpoint = RecordingCheckpoint.load(recording.checkpoint.manifest)
    assert checkpoint.data["segments"] == [[2, 9]]
    assert len(checkpoint.data["completed"]) == 1


def test_recording_can_exceed_estimate_and_commit_actual_eof(recording):
    recording.start()
    for frame in range(2, 12):
        recording.write(None, frame)
    assert recording.current_path is not None
    recording.finish_partial(video_end=11)

    checkpoint = RecordingCheckpoint.load(recording.checkpoint.manifest)
    assert checkpoint.data["segments"] == [[2, 11]]
    assert checkpoint.data["full_video_end"] == 11
    assert recording.completed_frames == 10


def test_premature_eof_keeps_unread_range(recording):
    recording.start()
    for frame in range(2, 7):
        recording.write(None, frame)
    recording.finish_partial(keep_tail=True)

    checkpoint = RecordingCheckpoint.load(recording.checkpoint.manifest)
    assert checkpoint.data["segments"] == [[2, 6], [7, 9]]
    assert "full_video_end" not in checkpoint.data
    assert len(checkpoint.data["completed"]) == 1


def test_manual_stop_without_frames_does_not_commit(recording):
    recording.start()
    with pytest.raises(CheckpointError, match="No completed recording frames"):
        recording.finish_partial()
    checkpoint = RecordingCheckpoint.load(recording.checkpoint.manifest)
    assert checkpoint.data["segments"] == [[2, 9]]
    assert checkpoint.data["completed"] == []


def test_refuses_to_delete_media_named_as_next_segment(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    directory = tmp_path / "parts"
    directory.mkdir()
    media = directory / "recovery-checkpoint-000000.mp4"
    media.write_bytes(b"source")
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    checkpoint = _create_checkpoint(directory, media, workspace, [(0, 3)])
    recording = RollingRecording(
        checkpoint, RecordingEncoderStub(), 32, 32, 5, {}, None
    )
    with pytest.raises(CheckpointError, match="recording dependency"):
        recording.start()
    assert media.read_bytes() == b"source"


@pytest.mark.gpu
@pytest.mark.parametrize("interrupt", [False, True])
def test_ffmpeg_nvenc_fragmented_recording_finalizes(tmp_path, interrupt):
    from app.processors.video_utils.nv_video_codec import is_pynv_available
    from app.processors.video_utils.video_encoding import FFmpegEncoder

    if not is_pynv_available() or not shutil.which("ffprobe"):
        pytest.skip("PyNvVideoCodec, CUDA and ffprobe are required")
    media = tmp_path / "source.mp4"
    fps = 5
    frame_count = 130 if interrupt else 16
    dropped = {2, 18, 52, 103} if interrupt else set()
    kept_frames = [frame for frame in range(frame_count) if frame not in dropped]
    width, height = 320, 180
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={width}x{height}:rate={fps}",
            "-frames:v",
            str(frame_count),
            "-c:v",
            "mpeg4",
            "-y",
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    checkpoint = _create_checkpoint(
        tmp_path / "parts", media, workspace, [(0, frame_count - 1)]
    )
    control = {
        "PyNvVideoCodecEncodeToggle": True,
        "HDREncodeToggle": False,
        "FrameEnhancerEnableToggle": False,
        "FrameEnhancerDownToggle": False,
        "FFMpegOptionsToggle": True,
        "FFAutoMatchSourceQualityToggle": False,
        "NvEncCodecSelection": "hevc",
        "NvEncTuningSelection": "high_quality",
        "FFPresetsSDRSelection": "p4",
        "FFQualitySlider": 18,
        "FFSpatialAQToggle": True,
        "FFTemporalAQToggle": True,
    }
    encoder = FFmpegEncoder()
    rolling = RollingRecording(checkpoint, encoder, width, height, fps, control, 0)
    assert rolling.start()
    for frame_number in range(frame_count - 5 if interrupt else frame_count):
        if frame_number in dropped:
            continue
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[..., 0] = frame_number
        frame[..., 1] = 120
        rolling.write(frame, frame_number)
    if interrupt:
        path = rolling.current_path
        process = encoder.recording_sp
        try:
            deadline = time.monotonic() + 10
            while not (path.is_file() and _complete_fragment_end(path)):
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
        finally:
            if process.poll() is None:
                process.kill()
            encoder.close_process(abort=True)
        checkpoint = RecordingCheckpoint.load(checkpoint.manifest)
        rolling = RollingRecording(checkpoint, encoder, width, height, fps, control, 0)
        start = rolling.next_frame
        assert 0 < start < frame_count
        assert start == kept_frames[rolling.completed_frames]
        assert rolling.start()
        for frame_number in range(start, frame_count):
            if frame_number in dropped:
                continue
            frame[..., 0] = frame_number
            rolling.write(frame, frame_number)
    rolling.finish_partial(video_end=frame_count - 1)
    assert rolling.completed_frames == len(kept_frames)
    final = tmp_path / "final.mp4"
    checkpoint.finalize(final, fps)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_tag_string,pix_fmt,color_space,color_transfer,color_primaries",
            "-of",
            "json",
            str(final),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_tag_string"] == "hvc1"
    assert stream["pix_fmt"] == "yuv420p"
    assert stream["color_space"] == "bt709"
    assert stream["color_transfer"] == "bt709"
    assert stream["color_primaries"] == "bt709"
    timestamps = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(final),
        ],
        text=True,
    )
    np.testing.assert_allclose(
        [
            float(frame["best_effort_timestamp_time"])
            for frame in json.loads(timestamps)["frames"]
        ],
        np.arange(len(kept_frames)) / fps,
        atol=0.0001,
    )


def test_source_audio_probe_uses_stream_metadata_despite_diagnostics(
    monkeypatch, tmp_path, capsys
):
    from app.processors.video_utils import recording_checkpoint as module

    result = subprocess.CompletedProcess(
        [],
        0,
        json.dumps(
            {
                "streams": [
                    {"codec_type": "video", "start_time": "2"},
                    {"codec_type": "audio"},
                ],
                "format": {"start_time": "1"},
            }
        ),
        "Referenced QT chapter track not found\nOther container metadata diagnostic",
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: result)
    source = tmp_path / "source.mp4"
    assert module._source_audio_timing(source) == (True, 1.0)
    assert result.stderr in capsys.readouterr().out
    result.stdout = '{"streams": [{"codec_type": "audio"}]}'
    with pytest.raises(module.CheckpointError, match="Source video stream is missing"):
        module._source_audio_timing(source)


def test_source_input_options_checks_container_header_and_retries_ignore_chapters(
    checkpoint, tmp_path, monkeypatch
):
    from app.processors.video_utils import recording_checkpoint as module

    mp4_file = tmp_path / "real.mp4"
    mp4_file.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00")
    assert module._source_input_options(mp4_file) == ["-ignore_chapters", "1"]

    mpegts_as_mp4 = tmp_path / "ts_named.mp4"
    mpegts_as_mp4.write_bytes(b"\x47\x40\x00\x10" + b"\x00" * 184)
    assert module._source_input_options(mpegts_as_mp4) == []

    # Fallback: if FFmpeg rejects -ignore_chapters anyway, finalize retries without it.
    for index in range(2):
        part = _part(checkpoint, index)
        _make_segment(part, 4)
        checkpoint.commit_segment(part)
    checkpoint.data["full_video_end"] = 7
    monkeypatch.setattr(module, "_source_audio_timing", lambda _path: (True, 0.0))
    monkeypatch.setattr(
        module, "_source_input_options", lambda _path: ["-ignore_chapters", "1"]
    )
    seen_ignore = []

    def mux_reject_ignore_chapters(args, _progress):
        has_opt = "-ignore_chapters" in args
        seen_ignore.append(has_opt)
        if has_opt:
            return subprocess.CompletedProcess(
                args, 1, stderr="Option ignore_chapters not found."
            )
        return subprocess.CompletedProcess(args, 1, stderr="mock stop after retry")

    monkeypatch.setattr(module, "_run_mux", mux_reject_ignore_chapters)
    with pytest.raises(CheckpointError, match="mock stop after retry"):
        checkpoint.finalize(tmp_path / "output.mp4", 5)
    assert seen_ignore == [True, False]
