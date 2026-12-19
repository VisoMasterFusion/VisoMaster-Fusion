"""Persistent, ordered progress for a Job Manager batch."""

import os
from pathlib import Path

from app.processors.video_utils.recording_checkpoint import (
    CheckpointError,
    _file_hash,
    _file_stamp,
    _resolve_path,
)
from app.processors.video_utils.recovery_session import (
    BATCH_VERSION,
    KEEP_RECOVERY_FILES,
    load_session,
    save_session,
)


def archive_completed_job(source: Path, target: Path, expected_sha256: str) -> bool:
    """Archive the processed revision while leaving edited or conflicting jobs in place."""
    try:
        stamp = _file_stamp(source)
    except FileNotFoundError:
        return False
    if _file_hash(source) != expected_sha256 or _file_stamp(source) != stamp:
        print(f"[WARN] Leaving changed job file in place: {source}", flush=True)
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    already_archived = target.exists()
    if already_archived and _file_hash(target) != expected_sha256:
        print(f"[WARN] Leaving conflicting job archive in place: {target}", flush=True)
        return False
    if _file_stamp(source) != stamp:
        print(f"[WARN] Leaving changed job file in place: {source}", flush=True)
        return False
    if already_archived:
        source.unlink()
    elif os.name == "nt":
        source.rename(target)
    else:
        os.link(source, target)
        if _file_stamp(source) == stamp:
            source.unlink()
    return True


class JobRecoveryQueue:
    def __init__(self, directory: Path, data: dict):
        self.directory = Path(directory).resolve()
        self.data = data

    @classmethod
    def create(
        cls,
        directory: Path,
        jobs_dir: Path,
        jobs: list[str],
        snapshot: dict,
        *,
        job_hashes: dict[str, str] | None = None,
    ) -> "JobRecoveryQueue":
        directory = Path(directory).resolve()
        jobs_dir = _resolve_path(jobs_dir, strict=True)
        if not jobs:
            raise CheckpointError("Cannot create an empty job recovery queue")
        entries = []
        seen = set()
        for name in jobs:
            if (
                not isinstance(name, str)
                or not name
                or Path(name).name != name
                or name in (".", "..")
                or os.path.normcase(name) in seen
            ):
                raise CheckpointError(f"Invalid or duplicate job name: {name!r}")
            seen.add(os.path.normcase(name))
            job_file = jobs_dir / f"{name}.json"
            if job_hashes is None and not job_file.is_file():
                raise CheckpointError(f"Job file is missing: {job_file}")
            digest = _file_hash(job_file) if job_hashes is None else job_hashes[name]
            entries.append({"name": name, "sha256": digest})
        existing = load_session(directory)
        if existing and existing["status"] == "active":
            raise CheckpointError(f"Recovery queue already exists: {directory}")
        data = {
            "version": BATCH_VERSION,
            "kind": "batch",
            "status": "active",
            "jobs_dir": str(jobs_dir),
            "snapshot": snapshot,
            "jobs": entries,
            "completed": [],
            "current_recording": None,
        }
        save_session(directory, data)
        return cls(directory, data)

    @classmethod
    def load(cls, directory: Path) -> "JobRecoveryQueue":
        directory = Path(directory).resolve(strict=True)
        try:
            data = load_session(directory)
            if not data or data.get("kind") != "batch":
                raise CheckpointError("Unsupported job recovery queue format")
            jobs = data["jobs"]
            completed = data["completed"]
            if (
                not isinstance(jobs, list)
                or not jobs
                or not isinstance(completed, list)
            ):
                raise CheckpointError("Invalid job recovery queue")
            if len(completed) > len(jobs):
                raise CheckpointError("Invalid completed job count")
            seen = set()
            for index, job in enumerate(jobs):
                name = job["name"]
                if (
                    not isinstance(name, str)
                    or not name
                    or Path(name).name != name
                    or name in (".", "..")
                    or os.path.normcase(name) in seen
                ):
                    raise CheckpointError("Invalid or duplicate job name")
                seen.add(os.path.normcase(name))
                result = completed[index] if index < len(completed) else None
                if result is not None:
                    if result["name"] != name:
                        raise CheckpointError("Finished jobs are not in queue order")
                    if result.get("incomplete") is not True and (
                        type(result["frames"]) is not int or result["frames"] <= 0
                    ):
                        raise CheckpointError(
                            f"Invalid completed job frame count: {name}"
                        )
                    continue
            current = data["current_recording"]
            if current is not None:
                if (
                    not isinstance(current, dict)
                    or len(completed) >= len(jobs)
                    or current["job_name"] != jobs[len(completed)]["name"]
                    or current["strategy"] not in ("resume", "restart")
                    or not isinstance(current["output"], str)
                    or not Path(current["output"]).is_absolute()
                ):
                    raise CheckpointError("Invalid current job")
            if data["status"] == "completed" and len(completed) != len(jobs):
                raise CheckpointError("Incomplete queue marked completed")
            if data["status"] != "active" and current is not None:
                raise CheckpointError("Inactive queue has an active job")
            return cls(directory, data)
        except CheckpointError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise CheckpointError(f"Cannot load job recovery queue: {exc}") from exc

    def _save(self, data: dict) -> None:
        save_session(self.directory, data)
        self.data = data

    def begin(self, recording: dict) -> None:
        name, strategy, output = (
            recording["job_name"],
            recording["strategy"],
            recording["output"],
        )
        if self.data["status"] != "active":
            raise CheckpointError("Job recovery queue is not active")
        index = len(self.data["completed"])
        if index >= len(self.data["jobs"]) or self.data["jobs"][index]["name"] != name:
            raise CheckpointError("Job must be started in queue order")
        if strategy not in ("resume", "restart"):
            raise CheckpointError(f"Unknown recovery strategy: {strategy}")
        output = _resolve_path(output)
        jobs_dir = Path(self.data["jobs_dir"])
        protected = {
            _resolve_path(self.data["snapshot"]["path"]),
            *(
                _resolve_path(jobs_dir / f"{job['name']}.json")
                for job in self.data["jobs"]
            ),
            *(
                _resolve_path(jobs_dir / "completed" / f"{job['name']}.json")
                for job in self.data["jobs"]
            ),
            *(
                Path(item["output"])
                for item in self.data["completed"]
                if "output" in item
            ),
        }
        if output in protected or output.is_relative_to(self.directory):
            raise CheckpointError("Job output would overwrite a recovery dependency")
        if output.is_dir():
            raise CheckpointError(f"Job output is a directory: {output}")
        if self.data["current_recording"] is not None:
            raise CheckpointError("A different job is already active")
        if _file_hash(jobs_dir / f"{name}.json") != self.data["jobs"][index]["sha256"]:
            raise CheckpointError(f"Job file changed: {name}")
        updated = dict(self.data)
        updated["current_recording"] = {**recording, "output": str(output)}
        self._save(updated)

    def skip_incomplete(self, name: str) -> None:
        current = self.data["current_recording"]
        index = len(self.data["completed"])
        if (
            self.data["status"] != "active"
            or index >= len(self.data["jobs"])
            or self.data["jobs"][index]["name"] != name
            or (current is not None and current["job_name"] != name)
        ):
            raise CheckpointError("Cannot skip a job out of queue order")
        result = {"name": name, "incomplete": True}
        if (
            current
            and current["strategy"] == "resume"
            and current.get("checkpoint_path")
        ):
            checkpoint = Path(current["checkpoint_path"])
            if checkpoint.is_file():
                result["recording"] = current
                (self.directory / KEEP_RECOVERY_FILES).touch(exist_ok=True)
                print(
                    f"[INFO] Recovery: retained checkpoint for '{name}': {checkpoint}",
                    flush=True,
                )
        self._save(
            {
                **self.data,
                "completed": [*self.data["completed"], result],
                "current_recording": None,
            }
        )

    def complete(self, name: str, *, published_frames: int | None) -> None:
        current = self.data["current_recording"]
        if not current or current["job_name"] != name:
            raise CheckpointError("Cannot complete a job that is not active")
        output = Path(current["output"])
        if not output.is_file():
            raise CheckpointError(f"Job output is missing: {output}")
        if _file_stamp(output)[2] <= 0:
            raise CheckpointError(f"Job output is empty: {output}")
        if type(published_frames) is not int or published_frames <= 0:
            raise CheckpointError(f"Job output has no video frames: {output}")
        result = {
            "name": name,
            "output": str(output),
            "frames": published_frames,
        }
        updated = dict(self.data)
        updated["completed"] = [*self.data["completed"], result]
        updated["current_recording"] = None
        self._save(updated)

    def finish(self, *, cancelled: bool = False) -> None:
        if self.data["status"] != "active":
            raise CheckpointError("Job recovery queue is not active")
        if not cancelled and len(self.data["completed"]) != len(self.data["jobs"]):
            raise CheckpointError("Cannot complete a batch with unfinished jobs")
        updated = dict(self.data)
        updated["status"] = "cancelled" if cancelled else "completed"
        updated["current_recording"] = None
        self._save(updated)
