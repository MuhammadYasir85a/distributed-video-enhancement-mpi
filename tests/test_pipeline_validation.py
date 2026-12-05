"""Check optimized segmentation, cache provenance, and validation profiles."""

from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.compression.configurations import CONFIGURATIONS
from src.core import segment_cache, segmenter, validation
from src.core.segmenter import Segment
from src.core.transcoder import TranscodeError
from src.core.video_info import file_sha256
from src.mpi_transcode import compare_speedup
from src.sequential_segmented import run_sequential_segmented
from tests.test_sequential_segmented import clip


def test_cache_validates_content_settings_version_and_manifest(tmp_path, monkeypatch):
    source = tmp_path / "source.mkv"
    source.write_bytes(b"input")
    work, cache = tmp_path / "work", tmp_path / "cache"
    work.mkdir()
    track = {"index": 0, "codec_name": "vp9", "time_base": "1/1000"}

    def copy_segment(_source, directory, seconds, threads, *, verify_decode, track):
        assert not verify_decode
        path = directory / "segment-000000.mkv"
        path.write_bytes(b"correct segment")
        return [Segment(0, path, Fraction(seconds))]

    split = Mock(side_effect=copy_segment)
    monkeypatch.setattr(segment_cache, "split_video", split)

    def prepare(seconds=5, version="fixture-v1", stream=track):
        return segment_cache.prepare_segments(
            source, work, seconds, 2, source_sha256=file_sha256(source),
            ffmpeg_version=version, track=stream, cache_dir=cache,
        )

    segments, first = prepare()
    assert first["status"] == "miss"
    assert prepare()[1] == {**first, "status": "hit"}
    assert split.call_count == 1
    for args in ((6,), (5, "fixture-v2"), (5, "fixture-v1", {**track, "time_base": "1/90000"})):
        assert prepare(*args)[1]["key"] != first["key"]

    segments[0].path.write_bytes(b"corrupt segment")  # Same byte length.
    fresh, state = prepare()
    assert state["status"] == "invalid"
    assert fresh[0].path.parent == work
    source.write_bytes(b"changed bytes")
    assert prepare()[1]["key"] != first["key"]


def test_strict_probe_rejects_error_logs_even_after_zero_exit(monkeypatch, tmp_path):
    fake = Mock(return_value=SimpleNamespace(stdout="{}", stderr="decode error\n"))
    monkeypatch.setattr(segmenter.subprocess, "run", fake)
    with pytest.raises(TranscodeError, match="decode error"):
        segmenter.probe(tmp_path / "bad.mp4", fail_on_diagnostics=True)


def test_strict_decode_identifies_first_non_increasing_frame(monkeypatch, tmp_path):
    probe = Mock(return_value={
        "streams": [{"codec_type": "video", "time_base": "1/1000", "index": 0}],
        "frames": [{"stream_index": 0, "best_effort_timestamp": tick} for tick in (0, 17, 17)],
    })
    monkeypatch.setattr(validation, "probe", probe)
    path = tmp_path / "wrong-timestamps.mp4"
    with pytest.raises(TranscodeError, match="Non-increasing video presentation timestamp at frame 3"):
        validation.decoded_media(path, 2)
    assert probe.call_args.kwargs["fail_on_diagnostics"] is True


def test_fast_report_records_evidence_but_not_decoded_validation(tmp_path, clip):
    from dataclasses import replace

    result = run_sequential_segmented(
        clip, tmp_path / "fast.mp4", 1, validation_mode="fast",
        settings=replace(CONFIGURATIONS["B"], width=128, height=72, threads=1),
    )
    checks = result["validation"]
    assert result["validation_mode"] == "fast"
    assert checks["status"] == "passed"
    assert checks["encoded_packet_order"] == checks["audio_stream_properties"] == "passed"
    assert checks["full_output_decode"] == checks["decoded_frame_timeline"] == "not_run"
    assert checks["validated_video_frames"] is None
    assert checks["frame_count_evidence"]["output_reported_frames"] == 120


def test_speedup_rejects_mixed_profile_and_cache_state():
    serial = {"mode": "sequential_segmented", "input_sha256": "input", "validation_mode": "strict"}
    assert "validation modes" in compare_speedup(serial, {**serial, "validation_mode": "fast"})["reason"]
    serial["segmentation_cache"] = {"status": "miss"}
    assert "cache states" in compare_speedup(
        serial, {**serial, "segmentation_cache": {"status": "hit"}},
    )["reason"]
