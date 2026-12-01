"""Exercise keyframe splitting and ordered reconstruction with real media."""

import shutil
import subprocess

import pytest

from src.core.merger import merge_segments
from src.core.segmenter import split_video
from src.core.transcoder import TranscodeError
from src.core.video_info import inspect_video
from src.segmented import run_round_trip


@pytest.fixture(params=[False, True], ids=["silent", "two-audio-tracks"])
def source(request, tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required.")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if not any(line.split()[1:2] == ["libx264"] for line in encoders.splitlines()):
        pytest.skip("libx264 is required.")
    path = tmp_path / "source clip.mp4"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30000/1001"]
    if request.param:
        command += [
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-map", "0:v", "-map", "1:a", "-map", "1:a", "-c:a", "aac",
        ]
    command += [
        "-t", "4", "-c:v", "libx264", "-threads:v", "1", "-g", "30",
        "-sc_threshold", "0", str(path),
    ]
    subprocess.run(command, check=True)
    return path


def test_round_trip_preserves_frame_and_audio_counts(source, tmp_path):
    output = tmp_path / "reconstructed clip.mp4"
    summary = run_round_trip(source, output, target_seconds=1, threads=1)
    assert summary["segment_count"] == 4
    assert [segment["index"] for segment in summary["segments"]] == [0, 1, 2, 3]
    assert all(segment["duration_seconds"] == pytest.approx(1.001)
               for segment in summary["segments"])
    original = inspect_video(source)
    reconstructed = inspect_video(output)
    assert reconstructed.frame_count == original.frame_count == 120
    assert reconstructed.audio_stream_count == original.audio_stream_count
    assert reconstructed.audio_stream_count in (0, 2)
    assert not list(tmp_path.glob(".segments-*"))
    assert not list(tmp_path.glob(".merge-*"))


def test_missing_tail_fails_without_publishing(source, tmp_path):
    directory = tmp_path / "segments"
    directory.mkdir()
    segments = split_video(source, directory, target_seconds=1, threads=1)
    output = tmp_path / "truncated.mp4"
    with pytest.raises(TranscodeError, match="changed the packet count"):
        merge_segments(source, segments[:-1], output, threads=1)
    assert not output.exists()
    assert not list(directory.glob("*.ffconcat"))
    assert not list(tmp_path.glob(".merge-*"))


def test_existing_output_is_protected(tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    output = tmp_path / "existing.mp4"
    output.write_bytes(b"original")
    with pytest.raises(TranscodeError, match="Expected a new MP4 output"):
        run_round_trip(source, output, target_seconds=1, threads=1)
    assert output.read_bytes() == b"original"
