"""Test the supported configuration ranges and controlled matrix."""

import pytest

from src.compression.configurations import CONFIGURATIONS, CompressionConfig
from src.core.transcoder import PRESETS, build_transcode_args, scale_filter


@pytest.mark.parametrize("crf", [0, 18, 23, 28, 51])
def test_valid_crf(crf):
    assert CompressionConfig(crf=crf).crf == crf


@pytest.mark.parametrize("crf", [-1, 52, 23.5, True])
def test_invalid_crf(crf):
    with pytest.raises(ValueError, match="[Cc][Rr][Ff]"):
        CompressionConfig(crf=crf)


@pytest.mark.parametrize("preset", PRESETS)
def test_valid_preset(preset):
    assert CompressionConfig(preset=preset).preset == preset


@pytest.mark.parametrize("settings", [
    {"preset": "unknown"}, {"width": 0}, {"width": 1279}, {"height": 719},
    {"threads": 0}, {"threads": 2.5}, {"gop": 0}, {"audio_policy": "copy"},
    {"codec": "libx265"}, {"pixel_format": "rgb24"},
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        CompressionConfig(**settings)


def test_control_matrix():
    assert [(key, item.preset, item.crf) for key, item in CONFIGURATIONS.items()] == [
        ("A", "veryfast", 18), ("B", "veryfast", 23), ("C", "veryfast", 28),
        ("D", "medium", 23), ("E", "slow", 23),
    ]
    assert {(c.width, c.height, c.threads, c.audio_policy) for c in CONFIGURATIONS.values()} == {
        (1280, 720, 2, "aac")
    }


def test_ffmpeg_arguments_use_literal_paths_and_shared_scaling(tmp_path):
    source, output = tmp_path / "my clip;name.mp4", tmp_path / "output clip.mp4"
    config = CompressionConfig(gop=60, audio_policy="drop")
    args = build_transcode_args(
        source, output, config, width=config.width, gop=config.gop, audio_policy=config.audio_policy,
    )
    assert args[args.index("-i") + 1] == str(source)
    assert args[-1] == str(output)
    assert args[args.index("-vf") + 1] == scale_filter(1280, 720, "yuv420p")
    assert args[args.index("-c:v") + 1] == "libx264"
    assert args[args.index("-threads:v") + 1] == "2"
    assert args[args.index("-g") + 1] == "60"
    assert "-an" in args and "0:a?" not in args
    default_args = build_transcode_args(source, output, CONFIGURATIONS["B"])
    assert "0:a?" in default_args and "scale=-2:720,format=yuv420p" in default_args
