"""Regression tests for the sequential baseline and output publication."""

import json
import shutil
import subprocess
import sys

import pytest

from src.core.transcoder import EncodingSettings, TranscodeError
from src.sequential import run_sequential


@pytest.fixture
def sample(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("The sequential integration test requires FFmpeg and FFprobe.")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if not any(line.split()[1:2] == ["libx264"] for line in encoders.splitlines()):
        pytest.skip("The sequential integration test requires libx264.")
    source = tmp_path / "source clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30000/1001",
         "-frames:v", "12", "-c:v", "libx264", "-threads:v", "1", str(source)],
        check=True,
    )
    return source


def test_cli_transcodes_and_saves_matching_report(sample, tmp_path):
    output = tmp_path / "output clip.mp4"
    report = tmp_path / "run.json"
    result = subprocess.run(
        [sys.executable, "-m", "src.sequential", str(sample), str(output),
         "--height", "72", "--threads", "1", "--report", str(report)],
        check=True, capture_output=True, text=True,
    )
    data = json.loads(report.read_text())
    assert json.loads(result.stdout) == data
    assert output.is_file()
    assert data["validation"] == "metadata and full decode passed"
    assert data["output"]["resolution"] == "128x72"
    assert data["output"]["average_frame_rate"] == "30000/1001"
    assert data["output"]["frame_count"] == 12
    assert data["output"]["audio_stream_count"] == 0
    assert 0 < data["timings_seconds"]["transcoding"] < data["timings_seconds"]["end_to_end"]


def test_refuses_to_overwrite_existing_output(tmp_path):
    existing = tmp_path / "existing.mp4"
    existing.write_bytes(b"original")
    with pytest.raises(TranscodeError, match="Output already exists"):
        run_sequential(tmp_path / "missing.mp4", existing, EncodingSettings())
    assert existing.read_bytes() == b"original"


def test_failed_validation_does_not_publish(sample, tmp_path, monkeypatch):
    def reject(*_args):
        raise TranscodeError("validation failed")

    monkeypatch.setattr("src.sequential.verify_decodable", reject)
    output = tmp_path / "out" / "failed.mp4"
    with pytest.raises(TranscodeError, match="validation failed"):
        run_sequential(sample, output, EncodingSettings(height=72, threads=1))
    assert list(output.parent.iterdir()) == []
