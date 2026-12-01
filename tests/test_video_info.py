"""Exercise video inspection with deterministic FFprobe responses."""

import json
import subprocess
from fractions import Fraction
from unittest.mock import Mock

import pytest

from src.core.video_info import VideoInspectionError, inspect_video


@pytest.fixture
def video_file(tmp_path):
    path = tmp_path / "sample clip.mp4"
    path.write_bytes(b"test")
    return path


@pytest.fixture
def probe(monkeypatch):
    mock = Mock()
    monkeypatch.setattr("src.core.video_info.subprocess.run", mock)
    return mock


def reply(probe, video=None, *, audio=(), container=None):
    video = {} if video is None else video
    streams = [{"codec_type": "video", **video}]
    streams.extend({"codec_type": "audio", **stream} for stream in audio)
    probe.return_value.stdout = json.dumps({"streams": streams, "format": container or {}})


def test_valid_metadata(video_file, probe):
    reply(
        probe,
        {"codec_name": "h264", "width": 1920, "height": 1080, "pix_fmt": "yuv420p",
         "bit_rate": "1800000", "nb_frames": "120", "avg_frame_rate": "30/1",
         "r_frame_rate": "30/1"},
        audio=({"codec_name": "aac", "sample_rate": "48000", "channels": 2}, {}),
        container={"format_name": "mov,mp4", "duration": "4.0"},
    )
    info = inspect_video(video_file)
    assert info.input_path == video_file
    assert info.file_size_bytes == 4
    assert info.file_size_mb == 0.000004
    assert info.container_format == "mov,mp4"
    assert info.duration_seconds == 4.0
    assert info.video_codec == "h264"
    assert (info.width, info.height, info.resolution) == (1920, 1080, "1920x1080")
    assert info.average_frame_rate == info.nominal_frame_rate == 30
    assert info.pixel_format == "yuv420p"
    assert info.video_bitrate_bps == 1_800_000
    assert (info.audio_codec, info.audio_stream_count) == ("aac", 2)
    assert (info.audio_sample_rate_hz, info.audio_channels) == (48_000, 2)
    assert info.frame_count == 120
    command = probe.call_args.args[0]
    assert command[0] == "ffprobe"
    assert command[-2:] == ["-i", str(video_file)]
    assert probe.call_args.kwargs["check"] is True


def test_fractional_frame_rates(video_file, probe):
    reply(probe, {"avg_frame_rate": "30000/1001", "r_frame_rate": "60000/1001"})
    info = inspect_video(video_file)
    assert info.average_frame_rate == Fraction(30000, 1001)
    assert info.nominal_frame_rate == Fraction(60000, 1001)


def test_no_audio_stream(video_file, probe):
    reply(probe)
    info = inspect_video(video_file)
    assert info.audio_stream_count == 0
    assert info.audio_codec is info.audio_sample_rate_hz is info.audio_channels is None


def test_missing_optional_fields(video_file, probe):
    reply(probe, {"duration": "5.0", "avg_frame_rate": "24/1", "nb_frames": "N/A"}, audio=({},))
    info = inspect_video(video_file)
    assert info.duration_seconds == 5.0
    assert info.audio_stream_count == 1
    assert info.resolution is info.video_bitrate_bps is info.frame_count is info.audio_codec is None


def test_zero_values_are_preserved(video_file, probe):
    reply(probe, {"duration": "7", "avg_frame_rate": "0/1", "nb_frames": "0", "bit_rate": "0"},
          container={"duration": "0"})
    info = inspect_video(video_file)
    assert info.duration_seconds == info.average_frame_rate == info.frame_count == info.video_bitrate_bps == 0


@pytest.mark.parametrize("value", ["0/0", "N/A", "garbage", "-30/1", None, {}])
def test_invalid_frame_rates(video_file, probe, value):
    reply(probe, {"avg_frame_rate": value, "r_frame_rate": value})
    info = inspect_video(video_file)
    assert info.average_frame_rate is info.nominal_frame_rate is None


@pytest.mark.parametrize("output", ["not JSON", "[]", '{"streams": [null]}', '{"format": []}'])
def test_malformed_probe_output(video_file, probe, output):
    probe.return_value.stdout = output
    with pytest.raises(VideoInspectionError, match="FFprobe"):
        inspect_video(video_file)


def test_invalid_path(tmp_path, probe):
    with pytest.raises(VideoInspectionError, match="Cannot access input file"):
        inspect_video(tmp_path / "missing.mp4")
    with pytest.raises(VideoInspectionError, match="not a regular file"):
        inspect_video(tmp_path)
    probe.assert_not_called()


def test_probe_failure(video_file, probe):
    probe.side_effect = subprocess.CalledProcessError(1, "ffprobe", stderr="Invalid data")
    with pytest.raises(VideoInspectionError, match="FFprobe failed.*Invalid data"):
        inspect_video(video_file)


def test_ffprobe_not_installed(video_file, probe):
    probe.side_effect = FileNotFoundError()
    with pytest.raises(VideoInspectionError, match="FFprobe is not installed"):
        inspect_video(video_file)


def test_no_video_stream(video_file, probe):
    probe.return_value.stdout = '{"streams": [{"codec_type": "audio"}]}'
    with pytest.raises(VideoInspectionError, match="No video stream found"):
        inspect_video(video_file)


def test_cover_art_is_skipped(video_file, probe):
    probe.return_value.stdout = json.dumps({"streams": [
        {"codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}},
        {"codec_type": "video", "codec_name": "h264"},
    ]})
    assert inspect_video(video_file).video_codec == "h264"
