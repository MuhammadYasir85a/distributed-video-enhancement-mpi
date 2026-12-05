"""Test quality parsing, ordinal frame pairing, and the reference recipe."""

from fractions import Fraction
from unittest.mock import Mock

import pytest

from src.compression import quality_metrics
from src.compression.configurations import CONFIGURATIONS
from src.core.transcoder import TranscodeError, scale_filter


STATS = """n:1 mse_avg:3.52
n:2 mse_avg:3.50
n:1 Y:0.981 All:0.984
n:2 Y:0.982 All:0.986
[Parsed_psnr_9 @ 0x1] PSNR y:38.05 average:42.678 min:42 max:43
[Parsed_ssim_10 @ 0x2] SSIM Y:0.9815 All:0.985000 (18.2)
"""


def test_parse_quality_summaries():
    result = quality_metrics.parse_quality_metrics(STATS, "1280x720", 2)
    assert result.psnr_db == 42.678
    assert result.ssim == 0.985
    assert result.reference_resolution == "1280x720"
    assert result.compared_frames == 2


def test_infinite_psnr_stays_json_safe():
    result = quality_metrics.parse_quality_metrics(STATS.replace("42.678", "inf"), "1280x720", 2)
    assert result.psnr_db == "inf"


@pytest.mark.parametrize("log", ["", STATS.replace("average:42.678", ""), STATS.splitlines()[0]])
def test_missing_metrics_raise(log):
    with pytest.raises(TranscodeError, match="both PSNR and SSIM"):
        quality_metrics.parse_quality_metrics(log, "1280x720", 2)


def test_missing_compared_frame_raises():
    with pytest.raises(TranscodeError, match="every expected frame"):
        quality_metrics.parse_quality_metrics(STATS.replace("n:2 mse_avg:3.50", ""), "1280x720", 2)


def test_reference_uses_shared_scale_format_and_does_not_repeat_frames(tmp_path):
    source, encoded = tmp_path / "source.mp4", tmp_path / "encoded.mp4"
    for settings in CONFIGURATIONS.values():
        args = quality_metrics.quality_args(source, encoded, settings)
        graph = args[args.index("-filter_complex") + 1]
        assert f"[1:V:0]{scale_filter(1280, 720, 'yuv420p')}" in graph
        assert graph.count("shortest=1:repeatlast=0") == 2
        assert graph.count("setpts=N") == 2


def test_frame_alignment_accepts_equivalent_time_bases(monkeypatch, tmp_path):
    timeline = Mock(side_effect=[(Fraction(1, 30000), [0, 1000]), (Fraction(1, 90), [0, 3])])
    monkeypatch.setattr(quality_metrics, "_frame_timeline", timeline)
    assert quality_metrics.validate_frame_timeline(tmp_path / "source", tmp_path / "output") == 2


@pytest.mark.parametrize("encoded_ticks", [[0], [0, 2000]])
def test_frame_alignment_rejects_missing_or_shifted_frames(monkeypatch, tmp_path, encoded_ticks):
    timeline = Mock(side_effect=[
        (Fraction(1, 30000), [0, 1000]), (Fraction(1, 30000), encoded_ticks),
    ])
    monkeypatch.setattr(quality_metrics, "_frame_timeline", timeline)
    with pytest.raises(TranscodeError, match="identical decoded frame counts|timestamp mismatch"):
        quality_metrics.validate_frame_timeline(tmp_path / "source", tmp_path / "output")


def test_strict_frame_alignment_checks_absolute_audio_video_offset(monkeypatch, tmp_path):
    timeline = Mock(side_effect=[
        (Fraction(1, 30000), [2000, 3000]), (Fraction(1, 30000), [0, 1000]),
    ])
    monkeypatch.setattr(quality_metrics, "_frame_timeline", timeline)
    with pytest.raises(TranscodeError, match="timestamp mismatch at frame 1"):
        quality_metrics.validate_frame_timeline(
            tmp_path / "source", tmp_path / "output", preserve_start=True,
        )
