import json

import pytest

from app.processors.video_utils.job_recovery_queue import (
    JobRecoveryQueue,
    archive_completed_job,
)
from app.processors.video_utils.recording_checkpoint import CheckpointError


@pytest.fixture
def queue(tmp_path):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "first.json").write_text('{"job": 1}', encoding="utf-8")
    (jobs / "second.json").write_text('{"job": 2}', encoding="utf-8")
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    return JobRecoveryQueue.create(
        tmp_path / "recovery", jobs, ["first", "second"], {"path": str(workspace)}
    )


@pytest.mark.parametrize("revision", ["unchanged", "edited", "conflicting_archive"])
def test_archive_keeps_edits_and_existing_conflicts(queue, tmp_path, revision):
    source = tmp_path / "jobs" / "first.json"
    target = source.parent / "completed" / source.name
    original = source.read_bytes()
    if revision == "edited":
        source.write_bytes(b"new revision")
    elif revision == "conflicting_archive":
        target.parent.mkdir()
        target.write_bytes(b"older archive")

    result = archive_completed_job(source, target, queue.data["jobs"][0]["sha256"])

    assert result is (revision == "unchanged")
    if revision == "edited":
        assert source.read_bytes() == b"new revision"
        assert not target.exists()
    elif revision == "conflicting_archive":
        assert source.read_bytes() == original
        assert target.read_bytes() == b"older archive"
    else:
        assert not source.exists()
        assert target.read_bytes() == original


def test_each_job_has_its_own_strategy_and_preserves_order(queue, tmp_path):
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    queue.begin({"job_name": "first", "strategy": "resume", "output": str(first)})
    resumed = JobRecoveryQueue.load(queue.directory)
    assert resumed.data["current_recording"]["strategy"] == "resume"
    first.write_bytes(b"finished first")
    resumed.complete("first", published_frames=2)
    resumed.begin({"job_name": "second", "strategy": "restart", "output": str(second)})
    resumed = JobRecoveryQueue.load(queue.directory)
    assert [entry["name"] for entry in resumed.data["completed"]] == ["first"]
    assert resumed.data["current_recording"]["strategy"] == "restart"
    second.write_bytes(b"finished second")
    resumed.complete("second", published_frames=2)
    resumed.finish()
    assert JobRecoveryQueue.load(queue.directory).data["status"] == "completed"


def test_image_publication_recovers_after_commit_failure(tmp_path, monkeypatch):
    image = tmp_path / "input.png"
    output = tmp_path / "output.png"
    queue = JobRecoveryQueue.create_media(
        tmp_path / "recovery",
        [(image, "image")],
        {"path": str(tmp_path / "snapshot.json")},
    )
    queue.begin(
        {
            "job_name": "0",
            "strategy": "restart",
            "media": str(image),
            "output": str(output),
        }
    )
    queue.image_stage_path().write_bytes(b"rendered image")

    def fail_commit(*_args, **_kwargs):
        raise OSError("Could not write completion record")

    monkeypatch.setattr(queue, "complete", fail_commit)
    with pytest.raises(OSError, match="completion record"):
        queue.publish_image()
    assert output.read_bytes() == b"rendered image"

    resumed = JobRecoveryQueue.load(queue.directory)
    output.write_bytes(b"another file")
    with pytest.raises(CheckpointError, match="different contents"):
        resumed.finish_prepared_image()
    assert output.read_bytes() == b"another file"
    output.write_bytes(b"rendered image")
    assert resumed.finish_prepared_image()
    assert resumed.data["current_recording"] is None
    assert resumed.data["completed"] == [{"name": "0", "output": str(output)}]


def test_rejects_reordering_and_invalid_output(queue, tmp_path):
    with pytest.raises(CheckpointError, match="queue order"):
        queue.begin(
            {
                "job_name": "second",
                "strategy": "restart",
                "output": str(tmp_path / "second.mp4"),
            }
        )
    output = tmp_path / "first.mp4"
    queue.begin({"job_name": "first", "strategy": "resume", "output": str(output)})
    with pytest.raises(CheckpointError, match="missing"):
        queue.complete("first", published_frames=2)
    output.write_bytes(b"no video frames")
    with pytest.raises(CheckpointError, match="no video frames"):
        queue.complete("first", published_frames=0)
    assert JobRecoveryQueue.load(queue.directory).data["completed"] == []


def test_queue_uses_published_frame_count(queue, tmp_path):
    output = tmp_path / "first.mp4"
    queue.begin({"job_name": "first", "strategy": "restart", "output": str(output)})
    output.touch()
    with pytest.raises(CheckpointError, match="empty"):
        queue.complete("first", published_frames=12)
    output.write_bytes(b"finished")
    queue.complete("first", published_frames=12)
    assert queue.data["completed"][0]["frames"] == 12


def test_rejects_changed_pending_job(queue, tmp_path):
    output = tmp_path / "first.mp4"
    queue.begin({"job_name": "first", "strategy": "resume", "output": str(output)})
    output.write_bytes(b"finished")
    queue.complete("first", published_frames=2)
    (tmp_path / "jobs" / "second.json").write_text('{"job": 3}')
    loaded = JobRecoveryQueue.load(queue.directory)
    with pytest.raises(CheckpointError, match="Job file changed"):
        loaded.begin(
            {
                "job_name": "second",
                "strategy": "resume",
                "output": str(tmp_path / "second.mp4"),
            }
        )


def test_resume_does_not_access_completed_output(queue, tmp_path, monkeypatch):
    output = tmp_path / "first.mp4"
    queue.begin({"job_name": "first", "strategy": "resume", "output": str(output)})
    output.write_bytes(b"finished")
    queue.complete("first", published_frames=2)
    output.rename(tmp_path / "archived.mp4")
    stat = type(output).stat

    def stat_without_completed_output(path, *args, **kwargs):
        assert path != output
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(type(output), "stat", stat_without_completed_output)

    resumed = JobRecoveryQueue.load(queue.directory)
    resumed.begin(
        {
            "job_name": "second",
            "strategy": "resume",
            "output": str(tmp_path / "second.mp4"),
        }
    )
    assert resumed.data["completed"][0]["name"] == "first"
    assert resumed.data["current_recording"]["job_name"] == "second"


def test_failed_persist_does_not_change_queue(queue, tmp_path, monkeypatch):
    def fail(_path, _data):
        raise OSError("disk full")

    monkeypatch.setattr(
        "app.processors.video_utils.recovery_session._write_json_atomic", fail
    )
    with pytest.raises(OSError, match="disk full"):
        queue.begin(
            {
                "job_name": "first",
                "strategy": "restart",
                "output": str(tmp_path / "first.mp4"),
            }
        )
    assert queue.data["current_recording"] is None
    manifest = json.loads((queue.directory / "session.json").read_text())
    assert manifest["current_recording"] is None


def test_failed_completion_keeps_recording_and_queue_position(
    queue, tmp_path, monkeypatch
):
    output = tmp_path / "first.mp4"
    queue.begin({"job_name": "first", "strategy": "resume", "output": str(output)})
    output.write_bytes(b"finished")

    def fail(_path, _data):
        raise OSError("disk full")

    monkeypatch.setattr(
        "app.processors.video_utils.recovery_session._write_json_atomic", fail
    )
    with pytest.raises(OSError, match="disk full"):
        queue.complete("first", published_frames=2)

    restored = JobRecoveryQueue.load(queue.directory)
    assert restored.data["completed"] == []
    assert restored.data["current_recording"]["job_name"] == "first"


def test_cancel_is_not_resumable(queue, tmp_path):
    queue.begin(
        {
            "job_name": "first",
            "strategy": "restart",
            "output": str(tmp_path / "first.mp4"),
        }
    )
    queue.finish(cancelled=True)
    loaded = JobRecoveryQueue.load(queue.directory)
    assert loaded.data["status"] == "cancelled"
    assert loaded.data["current_recording"] is None


def test_skip_retains_checkpoint_after_batch_finishes(queue, tmp_path):
    checkpoint = queue.directory / "recording.json"
    checkpoint.write_text("{}")
    recording = {
        "job_name": "first",
        "strategy": "resume",
        "output": str(tmp_path / "first.mp4"),
        "checkpoint_path": str(checkpoint),
    }
    queue.begin(recording)
    queue.skip_incomplete("first")
    queue.skip_incomplete("second")
    queue.finish()

    restored = JobRecoveryQueue.load(queue.directory)
    assert restored.data["current_recording"] is None
    assert restored.data["completed"][0]["recording"] == recording
    assert (queue.directory / ".keep-recovery-files").is_file()


@pytest.mark.parametrize("keep_archive", [True, False])
def test_recovery_after_completed_job_file_moves(queue, tmp_path, keep_archive):
    output = tmp_path / "first.mp4"
    queue.begin({"job_name": "first", "strategy": "resume", "output": str(output)})
    output.write_bytes(b"finished")
    queue.complete("first", published_frames=2)
    jobs = tmp_path / "jobs"
    (jobs / "completed").mkdir()
    archive = jobs / "completed" / "first.json"
    (jobs / "first.json").replace(archive)
    if not keep_archive:
        archive.unlink()

    loaded = JobRecoveryQueue.load(queue.directory)
    assert [entry["name"] for entry in loaded.data["completed"]] == ["first"]
    loaded.begin(
        {
            "job_name": "second",
            "strategy": "restart",
            "output": str(tmp_path / "second.mp4"),
        }
    )


def test_second_job_start_cannot_replace_current_recording(queue, tmp_path):
    output = tmp_path / "first.mp4"
    queue.begin({"job_name": "first", "strategy": "restart", "output": str(output)})
    loaded = JobRecoveryQueue.load(queue.directory)
    with pytest.raises(CheckpointError, match="different job"):
        loaded.begin({"job_name": "first", "strategy": "resume", "output": str(output)})
    with pytest.raises(CheckpointError, match="different job"):
        loaded.begin(
            {
                "job_name": "first",
                "strategy": "restart",
                "output": str(tmp_path / "other.mp4"),
            }
        )


def test_job_output_cannot_overwrite_recovery_files(queue, tmp_path):
    with pytest.raises(CheckpointError, match="overwrite"):
        queue.begin(
            {
                "job_name": "first",
                "strategy": "restart",
                "output": str(queue.directory / "session.json"),
            }
        )
    with pytest.raises(CheckpointError, match="overwrite"):
        queue.begin(
            {
                "job_name": "first",
                "strategy": "restart",
                "output": str(tmp_path / "jobs" / "first.json"),
            }
        )
