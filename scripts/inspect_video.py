"""Display video metadata as readable text or JSON."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.video_info import VideoInfo, VideoInspectionError, inspect_video


def _display(info: VideoInfo) -> None:
    average = info.average_frame_rate
    fields = {
        "Filename": info.input_path.name,
        "Resolution": info.resolution,
        "Codec": info.video_codec,
        "Average FPS": f"{float(average):.3f}".rstrip("0").rstrip(".") if average is not None else None,
        "Nominal FPS": info.nominal_frame_rate,
        "Duration (seconds)": info.duration_seconds,
        "File size": f"{info.file_size_mb:.3f} MB ({info.file_size_bytes} bytes)",
        "Container": info.container_format,
        "Pixel format": info.pixel_format,
        "Video bitrate (bps)": info.video_bitrate_bps,
        "Audio": info.audio_codec if info.audio_stream_count else "No audio",
        "Audio streams": info.audio_stream_count,
        "Audio sample rate (Hz)": info.audio_sample_rate_hz,
        "Audio channels": info.audio_channels,
        "Frame count": info.frame_count,
    }
    print("Video Information\n----------------------------")
    for label, value in fields.items():
        print(f"{label}: {value if value is not None else 'Unavailable'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="path to a local video file")
    parser.add_argument("--json", action="store_true", help="emit JSON metadata")
    args = parser.parse_args()
    try:
        info = inspect_video(args.video)
    except VideoInspectionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(asdict(info), default=str, indent=2))
    else:
        _display(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
