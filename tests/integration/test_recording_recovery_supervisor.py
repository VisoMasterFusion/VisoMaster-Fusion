import os
import shutil
import subprocess
import sys
import textwrap

import psutil
import pytest

from app.recording_watchdog import supervise
from app.processors.video_utils.recording_checkpoint import (
    RecordingCheckpoint,
    _probe_segment,
)
from app.processors.video_utils.recovery_session import (
    has_active_recovery,
    save_session,
)


@pytest.mark.skipif(os.name != "nt", reason="Windows watchdog is required")
def test_watchdog_resumes_mixed_batch_across_image_and_video_failures(tmp_path):
    from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue

    directory = tmp_path / "recovery"
    JobRecoveryQueue.create_media(
        directory,
        [
            (str(tmp_path / name), kind)
            for name, kind in (
                ("a.jpg", "image"),
                ("b.mp4", "video"),
                ("c.jpg", "image"),
            )
        ],
        {"path": str(directory / "snapshot.json")},
    )
    script = textwrap.dedent(
        """
        import os
        from pathlib import Path
        from app.recording_watchdog import wait_for_watchdog
        from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
        from app.processors.video_utils.recovery_session import (
            RECORDING_TEARDOWN_EXIT_CODE, exit_on_cuda_error, recovery_directory,
        )
        wait_for_watchdog()
        directory = recovery_directory()
        queue = JobRecoveryQueue.load(directory)
        if os.environ.get("VISOMASTER_RESUME_RECORDING") != "1":
            # Image CUDA failures can occur before an output has been reserved.
            exit_on_cuda_error(RuntimeError("CUDA illegal memory access"))
            # A clean exit leaves the journal active and fails the assertions below.
            raise SystemExit(0)
        index = len(queue.data["completed"])
        for job in queue.data["jobs"][index:]:
            name = job["name"]
            output = directory.parent / (name + ".out")
            if queue.data["current_recording"] is None:
                queue.begin({
                    "job_name": name, "media": job["media"],
                    "output": str(output), "strategy": "restart",
                })
                if job["type"] == "video":
                    os._exit(RECORDING_TEARDOWN_EXIT_CODE)
            if job["type"] == "image":
                queue.image_stage_path().write_bytes(name.encode())
                queue.publish_image()
            else:
                assert index == 1 and queue.data["current_recording"]["job_name"] == name
                output.write_bytes(name.encode())
                queue.complete(name, published_frames=1)
        queue.finish()
        """
    )
    environment = {
        **os.environ,
        "VISOMASTER_WATCHDOG_CHILD": "1",
        "VISOMASTER_RECOVERY_DIR": str(directory),
    }
    result = supervise(
        [sys.executable, "-c", script],
        environment,
        directory,
        lambda: has_active_recovery(directory),
        max_restarts=2,
        max_stalled_restarts=1,
    )
    assert result == 0
    assert not directory.exists()
    assert sorted(path.read_bytes() for path in tmp_path.glob("*.out")) == [
        b"0",
        b"1",
        b"2",
    ]


@pytest.mark.skipif(os.name != "nt", reason="Windows watchdog is required")
@pytest.mark.parametrize("source_container", ["mp4", "mpegts"])
@pytest.mark.parametrize("manual_restart", [False, True])
def test_watchdog_restarts_from_interrupted_fragmented_video(
    tmp_path, source_container, manual_restart
):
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
            "testsrc2=size=32x32:rate=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "1.6",
            "-c:v",
            "mpeg4" if source_container == "mp4" else "mpeg2video",
            "-c:a",
            "aac",
            "-f",
            source_container,
            "-y",
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    directory = tmp_path / "recovery"
    RecordingCheckpoint.create(
        directory / "recording.json",
        media,
        workspace,
        [(0, 7)],
        work_directory=directory / "segments",
    )
    save_session(directory, {"version": 1, "status": "active", "kind": "test"})
    output = tmp_path / "output.mp4"
    pid_file = tmp_path / "descendant.pid"
    script = textwrap.dedent(
        """
        import os, pathlib, subprocess, sys, time
        from app.recording_watchdog import wait_for_watchdog
        from app.processors.video_utils.recording_checkpoint import RecordingCheckpoint, _complete_fragment_end
        from app.processors.video_utils.rolling_recording import RollingRecording
        from app.processors.video_utils.recovery_session import (
            exit_on_cuda_error, load_session, save_session,
        )
        wait_for_watchdog()
        directory, output, pid_file = map(pathlib.Path, sys.argv[1:4])
        manual_restart = sys.argv[4] == 'manual'
        mux_args = [
            '-c:v', 'mpeg4', '-g', '2',
            '-movflags', '+empty_moov+default_base_moof+frag_keyframe',
            '-flush_packets', '1',
        ]
        checkpoint = RecordingCheckpoint.load(directory / 'recording.json')
        if os.environ.get('VISOMASTER_RESUME_RECORDING') != '1':
            path = checkpoint.prepare_work_file()
            if manual_restart:
                checkpoint.record_gap(0, 0)
            child = subprocess.Popen([
                'ffmpeg', '-v', 'error', '-re', '-f', 'lavfi', '-i',
                'testsrc2=size=32x32:rate=5', *mux_args, str(path),
            ])
            pid_file.write_text(str(child.pid))
            deadline = time.monotonic() + 10
            while not path.exists() or not _complete_fragment_end(path):
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('FFmpeg did not publish a fragment')
                time.sleep(0.02)
            if manual_restart:
                os._exit(17)
            exit_on_cuda_error(RuntimeError('CUDA illegal memory access'))
            raise RuntimeError('Fatal CUDA error did not terminate the child')
        class Encoder:
            def __init__(self):
                self.frames_written = 0
            def start_process(self, output_filename, **kwargs):
                self.output = output_filename
                self.frames_written = 0
                return True
            def write_frame(self, frame):
                self.frames_written += 1
                return True
            def close_process(self, **kwargs):
                subprocess.run([
                    'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                    'testsrc2=size=32x32:rate=5', '-frames:v', str(self.frames_written),
                    *mux_args, '-y', self.output,
                ], check=True, capture_output=True)
        rolling = RollingRecording(checkpoint, Encoder(), 32, 32, 5, {}, None)
        start = rolling.next_frame
        assert 0 < start < 8
        if manual_restart:
            assert os.environ['VISOMASTER_MANUAL_RECOVERY'] == '1'
            assert checkpoint.data['completed'][0]['skipped_frames'] == [0]
            assert start == rolling.completed_frames + 1
        rolling.start()
        for frame in range(start, 8):
            rolling.write(None, frame)
        rolling.finish_partial(video_end=7)
        checkpoint.finalize(output, 5)
        state = load_session(directory)
        state['status'] = 'completed'
        save_session(directory, state)
        """
    )
    environment = os.environ.copy()
    environment["VISOMASTER_WATCHDOG_CHILD"] = "1"
    environment["VISOMASTER_RECOVERY_DIR"] = str(directory)
    command = [
        sys.executable,
        "-c",
        script,
        str(directory),
        str(output),
        str(pid_file),
        "manual" if manual_restart else "auto",
    ]

    def can_resume():
        return has_active_recovery(directory)

    if manual_restart:
        assert (
            supervise(command, environment, directory, can_resume, max_restarts=0) == 17
        )
        assert not psutil.pid_exists(int(pid_file.read_text()))
        assert can_resume()
    result = supervise(
        command, environment, directory, can_resume, resume_on_start=manual_restart
    )
    assert result == 0
    assert not psutil.pid_exists(int(pid_file.read_text()))
    assert not directory.exists()
    frame_count, streams = _probe_segment(output)
    assert frame_count == (7 if manual_restart else 8)
    assert any(stream["codec_type"] == "audio" for stream in streams)
