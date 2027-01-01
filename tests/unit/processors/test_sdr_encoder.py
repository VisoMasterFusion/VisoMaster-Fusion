"""macOS SDR encoder selection, VideoToolbox quality mapping, and Intel fallback."""

import json
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.processors.utils import platform_support
from app.processors.video_utils import video_encoding


@pytest.fixture
def pick_encoder(monkeypatch):
    def pick(*, macos, apple_silicon=False, cuda=False, listing=""):
        monkeypatch.setattr(platform_support, "IS_MACOS", macos)
        monkeypatch.setattr(
            platform_support, "has_neural_engine", lambda: apple_silicon
        )
        monkeypatch.setattr(platform_support, "has_cuda", lambda: cuda)
        platform_support._ffmpeg_encoders_listing.cache_clear()
        monkeypatch.setattr(
            platform_support.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(stdout=listing),
        )
        try:
            return platform_support.sdr_hevc_encoder()
        finally:
            platform_support._ffmpeg_encoders_listing.cache_clear()

    return pick


def test_encoder_choice(pick_encoder):
    vt = " V....D hevc_videotoolbox VideoToolbox H.265 Encoder"
    assert pick_encoder(macos=False, cuda=True) == "hevc_nvenc"
    assert pick_encoder(macos=False) == "libx265"
    assert pick_encoder(macos=True, listing=vt) == "libx265"
    assert pick_encoder(macos=True, apple_silicon=True) == "libx265"
    assert (
        pick_encoder(macos=True, apple_silicon=True, listing=vt) == "hevc_videotoolbox"
    )


def test_videotoolbox_quality_scale_is_inverted_and_bounded():
    q = video_encoding.videotoolbox_quality
    assert 100 >= q(0) > q(18) > q(51) >= 1


@pytest.mark.parametrize(
    "codec,has_vt,expected_encoder",
    [
        ("hevc", True, "hevc_videotoolbox"),
        ("h264", True, "h264_videotoolbox"),
        ("hevc", False, "libx265"),
        ("h264", False, "libx264"),
        ("av1", True, "libsvtav1"),
    ],
)
def test_macos_sdr_encoder_args(codec, has_vt, expected_encoder):
    captured_args: list[str] = []

    def fake_popen(args, **_kwargs):
        captured_args.extend(args)
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("app.processors.video_utils.video_encoding.sys.platform", "darwin"),
        patch.object(platform_support, "has_videotoolbox_encoder", return_value=has_vt),
        patch(
            "app.processors.video_utils.video_encoding.subprocess.Popen",
            side_effect=fake_popen,
        ),
    ):
        ok = video_encoding.FFmpegEncoder().start_process(
            output_filename="out.mp4",
            frame_width=640,
            frame_height=480,
            fps=30.0,
            control={
                "NvEncCodecSelection": codec,
                "FFPresetsSDRSelection": "p7",
                "FFQualitySlider": 18,
                "FFSpatialAQToggle": True,
                "FFTemporalAQToggle": True,
                "HDREncodeToggle": False,
                "PyNvVideoCodecEncodeToggle": False,
            },
        )

    assert ok is True
    out_args = captured_args[captured_args.index("-c:v") :]
    assert out_args[1] == expected_encoder
    if expected_encoder.endswith("_videotoolbox"):
        assert "-allow_sw" in out_args
        assert "-q:v" in out_args
        q_val = int(out_args[out_args.index("-q:v") + 1])
        assert q_val == video_encoding.videotoolbox_quality(18)
        if expected_encoder == "hevc_videotoolbox":
            assert out_args[out_args.index("-pix_fmt") + 1] == "p010le"
            assert out_args[out_args.index("-profile:v") + 1] == "main10"
    elif expected_encoder == "libx265":
        assert out_args[out_args.index("-preset") + 1] == "slow"
        assert "-x265-params" in out_args
    elif expected_encoder == "libx264":
        assert out_args[out_args.index("-preset") + 1] == "slow"


@pytest.mark.skipif(
    sys.platform != "darwin" or not shutil.which("ffmpeg"),
    reason="macOS real-encoder check requires macOS and ffmpeg",
)
def test_macos_recording_produces_a_playable_file(tmp_path):
    """Runs the real SDR HEVC encoder selected on this Mac."""
    output = tmp_path / "out.mp4"
    encoder = video_encoding.FFmpegEncoder()
    assert encoder.start_process(str(output), 320, 240, 30.0, {})
    for i in range(10):
        assert encoder.write_frame(np.full((240, 320, 3), i * 20, np.uint8))
    encoder.close_process()

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json"]
        + [str(output)],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "hevc"
    assert stream["codec_tag_string"] == "hvc1"
    assert "10" in stream["pix_fmt"]
    assert int(stream["nb_read_frames"]) == 10
