"""Test experiment execution and reports with deterministic media doubles."""

import csv
import json
import subprocess
from dataclasses import replace
from fractions import Fraction
from unittest.mock import Mock

import pytest

from src.compression import experiments
from src.compression.configurations import CONFIGURATIONS
from src.compression.quality_metrics import QualityMetrics
from src.compression.reports import write_reports
from src.core.transcoder import TranscodeError
from src.core.video_info import VideoInfo, VideoInspectionError


@pytest.fixture
def media(tmp_path):
    source = tmp_path / "source clip.mp4"
    source.write_bytes(b"source")
    return VideoInfo(
        input_path=source, file_size_bytes=2000, file_size_mb=0.002, container_format="mp4",
        duration_seconds=30.0, video_codec="h264", width=1920, height=1080,
        resolution="1920x1080", average_frame_rate=Fraction(30), nominal_frame_rate=Fraction(30),
        pixel_format="yuv420p", video_bitrate_bps=500, audio_codec="mp3", audio_stream_count=2,
        audio_sample_rate_hz=48000, audio_channels=2, frame_count=900,
    )


@pytest.fixture
def mocked_ffmpeg(monkeypatch, media):
    def inspect(path):
        if path == media.input_path:
            return media
        if path.name == "input-clip.mp4":
            return replace(media, input_path=path)
        return replace(media, input_path=path, width=1280, height=720, resolution="1280x720",
                       file_size_bytes=1000, file_size_mb=0.001, audio_codec="aac")

    def encode(*args):
        from pathlib import Path

        Path(args[-1]).write_bytes(b"fake video")

    command = Mock(side_effect=encode)
    monkeypatch.setattr(experiments, "inspect_video", inspect)
    monkeypatch.setattr(experiments, "run_ffmpeg", command)
    monkeypatch.setattr(experiments, "verify_decodable", Mock())
    monkeypatch.setattr(experiments, "ffmpeg_version", lambda: "ffmpeg version test")
    return command


def test_reports_and_unique_output_directories(tmp_path, media, mocked_ffmpeg):
    output_dir = tmp_path / "output"
    report = experiments.run_experiments(
        media.input_path, output_dir, ["A", "B"], duration=30,
    )
    second = experiments.run_experiments(media.input_path, output_dir, ["A"], duration=30)
    assert report["run_id"] != second["run_id"]
    assert (report["output_directory"] / "A.mp4").is_file()
    assert (second["output_directory"] / "A.mp4").is_file()
    assert report["preparation"]["clip_extraction_seconds"] is not None
    assert report["preparation"]["included_in_per_experiment_times"] is False
    assert len([call for call in mocked_ffmpeg.call_args_list if "-t" in call.args]) == 2
    run_a, run_b = report["experiments"]
    assert run_a["input"] == run_b["input"]
    assert run_a["status"] == run_b["status"] == "success"
    assert run_a["output_file_bitrate_bps"] == 267

    json_path, csv_path = write_reports(report, tmp_path / "reports")
    data = json.loads(json_path.read_text())
    assert data["schema_version"] == 1
    assert len(data["effective_input"]["sha256"]) == 64
    assert data["effective_input"]["temporary_clip"] is True
    assert data["experiments"][0]["settings"]["crf"] == 18
    assert data["experiments"][0]["ffmpeg_command"][0] == "ffmpeg"
    with csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["experiment_id"] for row in rows] == ["A", "B"]
    assert rows[0]["resolution"] == "1280x720"
    assert rows[0]["encoding_seconds"] and not rows[0]["psnr_db"]
    with pytest.raises(FileExistsError):
        write_reports(report, tmp_path / "reports")


def test_ratios_use_effective_clip_size_and_actual_frame_count(media):
    output = replace(media, file_size_bytes=1000, width=1280, height=720)
    ratios = experiments.compression_ratios(media, output)
    assert ratios["input_file_to_output_file"] == 2
    assert ratios["estimated_raw_video_bytes"] == 1280 * 720 * 3 // 2 * 900
    assert ratios["estimated_raw_video_to_output_file"] == ratios["estimated_raw_video_bytes"] / 1000
    assert experiments.compression_ratios(
        media, replace(output, frame_count=None),
    )["estimated_raw_video_to_output_file"] is None


def test_missing_input_fails_before_creating_outputs(tmp_path):
    output = tmp_path / "output"
    with pytest.raises(VideoInspectionError, match="Cannot access input file"):
        experiments.run_experiments(tmp_path / "missing.mp4", output, ["B"], duration=30)
    assert not output.exists()


def test_ffmpeg_failure_does_not_publish(tmp_path, media, monkeypatch):
    monkeypatch.setattr(
        "src.core.transcoder.subprocess.run",
        Mock(side_effect=subprocess.CalledProcessError(1, "ffmpeg", stderr="broken input")),
    )
    result = experiments.run_configuration("B", CONFIGURATIONS["B"], media, tmp_path, "ffmpeg test", False)
    assert result["status"] == "failed"
    assert "broken input" in result["error"]
    assert result["timings_seconds"]["encoding"] is not None
    assert result["timings_seconds"]["quality_evaluation"] is None
    assert not (tmp_path / "B.mp4").exists()
    assert not list(tmp_path.glob(".encode-*"))


def test_timing_separates_quality_from_encoding(tmp_path, media, mocked_ffmpeg, monkeypatch):
    ticks = iter([0, 1, 3, 5, 10, 11])
    monkeypatch.setattr(experiments, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(
        "src.compression.quality_metrics.evaluate_quality",
        Mock(return_value=QualityMetrics(38.0, 0.98, "1280x720", 900)),
    )
    result = experiments.run_configuration("B", CONFIGURATIONS["B"], media, tmp_path, "test", True)
    assert result["status"] == "success"
    assert result["timings_seconds"] == {"encoding": 2, "quality_evaluation": 5, "total": 11}
    assert result["quality"]["compared_frames"] == 900


def test_quality_failure_is_reported(tmp_path, media, mocked_ffmpeg, monkeypatch):
    monkeypatch.setattr(
        "src.compression.quality_metrics.evaluate_quality",
        Mock(side_effect=TranscodeError("Quality alignment failed.")),
    )
    result = experiments.run_configuration("B", CONFIGURATIONS["B"], media, tmp_path, "test", True)
    assert result["status"] == "failed"
    assert result["quality"] is None
    assert result["error"] == "Quality alignment failed."
    assert not (tmp_path / "B.mp4").exists()
