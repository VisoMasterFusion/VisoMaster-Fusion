"""Persistent, ordered progress for job and media batches."""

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
    def create_media(
        cls, directory: Path, media_files: list[tuple[str, str]], snapshot: dict
    ) -> "JobRecoveryQueue":
        entries = [
            {"name": str(index), "media": str(_resolve_path(path)), "type": kind}
            for index, (path, kind) in enumerate(media_files)
        ]
        return cls._create(directory, entries, snapshot, queue_type="media")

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
        entries = cls.job_entries(jobs_dir, jobs, job_hashes=job_hashes)
        return cls._create(directory, entries, snapshot, jobs_dir=str(jobs_dir))

    @staticmethod
    def job_entries(
        jobs_dir: Path, jobs: list[str], *, job_hashes: dict[str, str] | None = None
    ) -> list[dict]:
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
        return entries

    def append_jobs(self, entries: list[dict]) -> None:
        if self.data["status"] != "active" or self.data.get("queue_type") == "media":
            raise CheckpointError("Job recovery queue is not active")
        seen = {os.path.normcase(job["name"]) for job in self.data["jobs"]}
        for entry in entries:
            name = os.path.normcase(entry["name"])
            if name in seen:
                raise CheckpointError(f"Job already in queue: {entry['name']}")
            seen.add(name)
        additions = [{**entry, "appended": True} for entry in entries]
        self._save({**self.data, "jobs": [*self.data["jobs"], *additions]})

    @classmethod
    def _create(cls, directory: Path, entries: list[dict], snapshot: dict, **metadata):
        if not entries:
            raise CheckpointError("Cannot create an empty recovery queue")
        existing = load_session(directory)
        if existing and existing["status"] == "active":
            raise CheckpointError(f"Recovery queue already exists: {directory}")
        data = {
            "version": BATCH_VERSION,
            "kind": "batch",
            "status": "active",
            **metadata,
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
            media_queue = data.get("queue_type") == "media"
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
                if media_queue and (
                    name != str(index)
                    or job["type"] not in ("image", "video")
                    or not Path(job["media"]).is_absolute()
                ):
                    raise CheckpointError("Invalid media queue item")
                result = completed[index] if index < len(completed) else None
                if result is not None:
                    if result["name"] != name:
                        raise CheckpointError("Finished jobs are not in queue order")
                    if result.get("incomplete") is True:
                        continue
                    if media_queue and job["type"] == "image":
                        if not Path(result["output"]).is_absolute():
                            raise CheckpointError(f"Invalid image output: {name}")
                    elif type(result["frames"]) is not int or result["frames"] <= 0:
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

    def begin(self, recording: dict) -> dict:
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
        media_queue = self.data.get("queue_type") == "media"
        entry = self.data["jobs"][index]
        protected = {
            _resolve_path(self.data["snapshot"]["path"]),
            *(
                _resolve_path(item["path"])
                for item in self.data["snapshot"].get("dependencies", ())
            ),
            *(
                Path(item["output"])
                for item in self.data["completed"]
                if "output" in item
            ),
        }
        if media_queue:
            protected.update(Path(item["media"]) for item in self.data["jobs"])
            if _resolve_path(recording["media"]) != Path(entry["media"]):
                raise CheckpointError(
                    "Media source does not match the active queue item"
                )
            if output in protected or output.exists():
                batch_id = Path(self.data["snapshot"]["path"]).stem
                batch_id = batch_id.removeprefix("snapshot-")
                output = output.with_name(
                    f"{output.stem}_{batch_id}_{name}{output.suffix}"
                )
                if output.exists():
                    raise CheckpointError(f"Media output already exists: {output}")
        if not media_queue:
            jobs_dir = Path(self.data["jobs_dir"])
            for job in self.data["jobs"]:
                filename = f"{job['name']}.json"
                protected.update(
                    (
                        _resolve_path(jobs_dir / filename),
                        _resolve_path(jobs_dir / "completed" / filename),
                    )
                )
            if _file_hash(jobs_dir / f"{name}.json") != entry["sha256"]:
                raise CheckpointError(f"Job file changed: {name}")
        if output in protected or output.is_relative_to(self.directory):
            raise CheckpointError("Job output would overwrite a recovery dependency")
        if output.is_dir():
            raise CheckpointError(f"Job output is a directory: {output}")
        if self.data["current_recording"] is not None:
            raise CheckpointError("A different job is already active")
        updated = dict(self.data)
        updated["current_recording"] = {**recording, "output": str(output)}
        self._save(updated)
        return updated["current_recording"]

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
        image = (
            self.data.get("queue_type") == "media"
            and self.data["jobs"][len(self.data["completed"])]["type"] == "image"
        )
        result: dict[str, str | int] = {
            "name": name,
            "output": str(output),
        }
        if not image:
            if type(published_frames) is not int or published_frames <= 0:
                raise CheckpointError(f"Job output has no video frames: {output}")
            result["frames"] = published_frames
        updated = dict(self.data)
        updated["completed"] = [*self.data["completed"], result]
        updated["current_recording"] = None
        self._save(updated)

    def image_stage_path(self) -> Path:
        current = self.data["current_recording"]
        output = Path(current["output"])
        token = Path(self.data["snapshot"]["path"]).stem
        return output.with_name(f".{token}-{current['job_name']}.part")

    def publish_image(self) -> None:
        current = self.data["current_recording"]
        prepared = {**current, "image_sha256": _file_hash(self.image_stage_path())}
        self._save({**self.data, "current_recording": prepared})
        if not self.finish_prepared_image():
            raise CheckpointError("The prepared image output is missing")

    def finish_prepared_image(self) -> bool:
        """Complete publication, including a crash after rename and before commit."""
        current = self.data["current_recording"] or {}
        digest = current.get("image_sha256")
        if not digest:
            return False
        output = Path(current["output"])
        staged = self.image_stage_path()
        if not output.exists():
            if not staged.exists():
                return False
            if _file_hash(staged) != digest:
                raise CheckpointError(f"Prepared image changed: {staged}")
            if os.name == "nt":
                staged.rename(output)
            else:
                os.link(staged, output)
        elif _file_hash(output) != digest:
            raise CheckpointError(
                f"Image output already exists with different contents: {output}"
            )
        staged.unlink(missing_ok=True)
        self.complete(current["job_name"], published_frames=None)
        return True

    def finish(self, *, cancelled: bool = False) -> None:
        if self.data["status"] != "active":
            raise CheckpointError("Job recovery queue is not active")
        if not cancelled and len(self.data["completed"]) != len(self.data["jobs"]):
            raise CheckpointError("Cannot complete a batch with unfinished jobs")
        updated = dict(self.data)
        updated["status"] = "cancelled" if cancelled else "completed"
        updated["current_recording"] = None
        self._save(updated)
