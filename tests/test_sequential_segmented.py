"""Check the equivalent-work sequential baseline on short generated media."""

import csv
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

import pytest

from src import sequential_segmented, validate_output
from src.compression.configurations import CONFIGURATIONS
from src.core import merger, validation
from src.core.segmenter import _matroska_durations
from src.core.transcoder import TranscodeError
from src.core.video_info import VideoInspectionError, inspect_video


@pytest.fixture
def clip(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required.")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if not any(line.split()[1:2] == ["libx264"] for line in encoders.splitlines()):
        pytest.skip("libx264 is required.")
    source = tmp_path / "benchmark clip.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30000/1001",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "4",
        "-map", "0:v", "-map", "1:a", "-map", "1:a",
        "-c:v", "libx264", "-threads:v", "1", "-g", "30", "-sc_threshold", "0",
        "-c:a", "aac", str(source),
    ], check=True)
    return source


def test_segmented_pipeline_checks_frame_order_timestamps_and_audio(tmp_path, clip):
    destination = tmp_path / "encoded and merged.mp4"
    settings = replace(CONFIGURATIONS["B"], width=128, height=72, threads=1)
    result = sequential_segmented.run_sequential_segmented(
        clip, destination, 1, settings=settings, quality=True,
    )

    assert result["segment_count"] == 4
    assert [row["segment_index"] for row in result["segments"]] == [0, 1, 2, 3]
    assert [row["encoded_video_packets"] for row in result["segments"]] == [30] * 4
    assert result["segments"][1]["start_seconds_from_first_frame"] == pytest.approx(1.001)
    assert result["quality"]["compared_frames"] == result["validation"]["validated_video_frames"] == 120
    assert result["settings"]["audio_policy"] == "copy_source_once"

    output = inspect_video(destination)
    assert output.resolution == "128x72"
    assert output.frame_count == 120
    assert output.audio_stream_count == 2
    times = result["timings_seconds"]
    assert 0 < times["sum_of_segment_encode_times"] <= times["encode_segments"]
    assert times["baseline_end_to_end"] < times["workflow_total"]
    assert times["quality_evaluation"] > 0
    assert not list(tmp_path.glob(".sequential-segments-*"))


def test_validation_failure_leaves_no_output(tmp_path, clip, monkeypatch):
    destination = tmp_path / "invalid.mp4"
    settings = replace(CONFIGURATIONS["B"], width=128, height=72, threads=1)
    reject = Mock(side_effect=TranscodeError("audio timing mismatch"))
    monkeypatch.setattr(validation, "validate_copied_audio", reject)
    with pytest.raises(TranscodeError, match="audio timing mismatch"):
        sequential_segmented.run_sequential_segmented(clip, destination, 1, settings=settings)
    assert not destination.exists()
    assert not list(tmp_path.glob(".sequential-segments-*"))


def test_refuses_to_overwrite_existing_video(tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    output = tmp_path / "existing.mp4"
    output.write_bytes(b"original")
    with pytest.raises(TranscodeError, match="Expected a new MP4 output"):
        sequential_segmented.run_sequential_segmented(source, output)
    assert output.read_bytes() == b"original"


def test_cli_writes_json_and_csv_without_overwrite(tmp_path, monkeypatch):
    output = tmp_path / "result.mp4"
    report = tmp_path / "reports" / "result.json"
    run = Mock(return_value={
        "segment_count": 2,
        "segments": [{"segment_index": 0, "encoding_seconds": 1.2},
                     {"segment_index": 1, "encoding_seconds": 1.5}],
        "output": {"input_path": output},
        "timings_seconds": {"baseline_end_to_end": 3.4},
    })
    monkeypatch.setattr(sequential_segmented, "run_sequential_segmented", run)
    monkeypatch.setattr(sys, "argv", [
        "sequential_segmented", "input.mp4", str(output),
        "--segment-seconds", "5", "--threads", "1", "--report", str(report),
    ])
    assert sequential_segmented.main() == 0
    assert run.call_args.args == (Path("input.mp4"), output, 5)
    assert run.call_args.kwargs["settings"].threads == 1
    assert json.loads(report.read_text())["timings_seconds"]["baseline_end_to_end"] == 3.4
    with report.with_suffix(".segments.csv").open(newline="") as file:
        assert [row["segment_index"] for row in csv.DictReader(file)] == ["0", "1"]
    assert sequential_segmented.main() == 1
    assert run.call_count == 1


def test_vp9_matroska_keeps_60fps_and_encodes_opus_once(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required.")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    names = {fields[1] for line in encoders.splitlines() if len(fields := line.split()) >= 2}
    if not {"libvpx-vp9", "libopus", "libx264", "aac"} <= names:
        pytest.skip("VP9, Opus, H.264 and AAC encoders are required.")
    source = tmp_path / "60 fps test.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=60",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "3",
        "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8",
        "-lag-in-frames", "0", "-g", "61", "-threads:v", "1",
        "-c:a", "libopus", str(source),
    ], check=True)
    destination = tmp_path / "60 fps result.mp4"
    settings = replace(CONFIGURATIONS["B"], width=128, height=72, threads=1)
    result = sequential_segmented.run_sequential_segmented(
        source, destination, 1, settings=settings, quality=True,
    )

    assert result["segment_count"] >= 2
    assert result["settings"]["frame_rate_policy"] == "preserve_source_timestamps"
    assert result["settings"]["audio_policy"] == "encode_aac_once_128k"
    assert result["validation"]["aac_audio_timing_and_continuity"] == "passed"
    assert result["quality"]["compared_frames"] == result["validation"]["validated_video_frames"] == 180
    original, output = inspect_video(source), inspect_video(destination)
    assert (original.video_codec, original.audio_codec) == ("vp9", "opus")
    assert (output.video_codec, output.audio_codec) == ("h264", "aac")
    assert output.resolution == "128x72"
    assert output.audio_stream_count == 1
    assert float(output.average_frame_rate) == pytest.approx(60.0, abs=0.1)
    assert output.frame_count == 180
    assert result["compression"]["input_file_to_output_file_ratio"] == pytest.approx(
        original.file_size_bytes / output.file_size_bytes,
    )

    benchmark = tmp_path / "benchmark.json"
    benchmark_bytes = json.dumps(result, default=str).encode()
    benchmark.write_bytes(benchmark_bytes)
    validation_path = tmp_path / "strict.json"
    args = ["--benchmark-report", str(benchmark), "--expected-frames", "180", "--report"]
    assert validate_output.main([*args, str(validation_path)]) == 0
    strict = json.loads(validation_path.read_text())
    assert strict["validation"]["validated_video_frames"] == 180
    assert strict["decoded_source_video_frames"] == strict["decoded_output_video_frames"] == 180
    assert strict["validation_elapsed_seconds"] > 0
    assert all(check["status"] == "passed" for check in strict["validation"]["checks"].values())
    assert benchmark.read_bytes() == benchmark_bytes

    # Packet metadata still reports 180 frames, but the independent decode finds fewer.
    decode = Mock(return_value=((Fraction(1, 1000), list(range(179))), []))
    monkeypatch.setattr(validate_output, "decoded_media", decode)
    failed_path = tmp_path / "failed.json"
    assert validate_output.main([*args, str(failed_path)]) == 1
    failed = json.loads(failed_path.read_text())
    assert failed["decoded_output_video_frames"] == 179
    assert failed["validation"]["status"] == "failed"
    assert failed["validation"]["failure"] == {
        "check": "decoded_video_frame_count",
        "error": "Expected 180 decoded video frames, found 179.",
    }
    assert failed["validation"]["checks"]["full_source_decode"]["status"] == "not_run"
    decode.assert_called_once_with(destination, 1)
    assert benchmark.read_bytes() == benchmark_bytes

    with pytest.raises(SystemExit, match="2"):
        validate_output.main([*args, str(benchmark)])
    assert benchmark.read_bytes() == benchmark_bytes


def test_matroska_durations_use_next_cut_instead_of_rounded_packet_end(tmp_path):
    cuts = tmp_path / "cuts.csv"
    cuts.write_text(
        "segment-000000.mkv,0.000,1.016\n"
        "segment-000001.mkv,1.017,2.033\n"
        "segment-000002.mkv,2.034,3.000\n",
        encoding="utf-8",
    )
    paths = [tmp_path / f"segment-{index:06d}.mkv" for index in range(3)]
    assert _matroska_durations(cuts, paths, Fraction()) == [
        Fraction("1.017"), Fraction("1.017"), Fraction("0.966"),
    ]


def test_aac_timeline_gap_is_rejected(tmp_path, monkeypatch):
    source = merger.AudioTimeline("opus", 2, 48000, Fraction(0), Fraction(3), 144000, Fraction())
    bad_audio = replace(source, codec="aac", largest_discontinuity=Fraction(3, 1000))
    monkeypatch.setattr(merger, "_audio_timelines", Mock(side_effect=[[source], [bad_audio]]))
    with pytest.raises(TranscodeError, match="gap or overlap"):
        merger.validate_aac_audio(tmp_path / "source.mkv", tmp_path / "result.mp4")


@pytest.mark.parametrize("existing", [False, True], ids=["missing", "invalid"])
def test_bad_mkv_leaves_no_output(tmp_path, existing):
    source = tmp_path / "bad.mkv"
    if existing:
        source.write_bytes(b"invalid Matroska file")
    result = tmp_path / "result.mp4"
    with pytest.raises((TranscodeError, VideoInspectionError)):
        sequential_segmented.run_sequential_segmented(source, result)
    assert not result.exists()
