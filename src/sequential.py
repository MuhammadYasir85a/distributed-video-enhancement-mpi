"""Run the Phase 2 whole-video sequential transcoding baseline."""

import argparse
import json
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.core.transcoder import (
    PRESETS, EncodingSettings, TranscodeError, ffmpeg_version,
    transcode_video, verify_decodable,
)
from src.core.video_info import VideoInfo, VideoInspectionError, inspect_video


def validate_output(
    source: VideoInfo, output: VideoInfo, settings: EncodingSettings, *, audio_policy: str = "aac",
) -> None:
    """Check metadata invariants before a full decode."""
    if (output.file_size_bytes <= 0 or output.height != settings.height
            or output.width is None or output.width < 2 or output.width % 2
            or output.video_codec != "h264" or output.pixel_format != "yuv420p"):
        raise TranscodeError("Output is empty or does not match the expected video encoding.")
    expected_audio_count = source.audio_stream_count if audio_policy == "aac" else 0
    if (output.audio_stream_count != expected_audio_count
            or (output.audio_stream_count and output.audio_codec != "aac")):
        raise TranscodeError("Output audio does not match the expected stream count or codec.")
    if output.duration_seconds is None or output.duration_seconds <= 0:
        raise TranscodeError("Output duration is unavailable or invalid.")
    if (source.duration_seconds is not None
            and abs(output.duration_seconds - source.duration_seconds) > 0.25):
        raise TranscodeError("Output duration differs from the input by more than 0.25 seconds.")
    if (source.frame_count is not None and output.frame_count is not None
            and source.frame_count != output.frame_count):
        raise TranscodeError("Output frame count differs from the input.")


def run_sequential(source: Path, destination: Path, settings: EncodingSettings) -> dict:
    """Inspect, encode, validate, and publish a whole-video serial baseline."""
    source = source.expanduser().resolve()
    destination = destination.expanduser().absolute()
    if destination.suffix.lower() != ".mp4":
        raise TranscodeError("Output filename must end in .mp4.")
    if destination.exists() or destination.is_symlink():
        raise TranscodeError(f"Output already exists: {destination}")

    version = ffmpeg_version()
    start = perf_counter()
    input_info = inspect_video(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".transcode-", dir=destination.parent) as work:
        staged_video = Path(work) / "video.mp4"
        encode_start = perf_counter()
        transcode_video(source, staged_video, settings)
        encode_end = perf_counter()
        output_info = inspect_video(staged_video)
        validate_output(input_info, output_info, settings)
        verify_decodable(staged_video, settings.threads)
        destination.hardlink_to(staged_video)
    finished = perf_counter()
    media_seconds = input_info.duration_seconds

    return {
        "mode": "sequential_whole_video",
        "environment": {
            "ffmpeg": version, "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "settings": {
            **asdict(settings), "video_encoder": "libx264", "pixel_format": "yuv420p",
            "frame_timing": "passthrough", "audio_encoder": "aac",
            "audio_bitrate_bps_per_stream": 128_000,
        },
        "input": asdict(input_info),
        "output": asdict(replace(output_info, input_path=destination)),
        "validation": "metadata and full decode passed",
        "timings_seconds": {
            "input_inspection_and_setup": encode_start - start,
            "transcoding": encode_end - encode_start,
            "validation_and_publish": finished - encode_end,
            "end_to_end": finished - start,
        },
        "media_seconds_per_transcoding_second": (
            media_seconds / (encode_end - encode_start) if media_seconds is not None else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--preset", choices=PRESETS, default="veryfast")
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--report", type=Path, help="also save JSON to a new report file")
    args = parser.parse_args()
    try:
        settings = EncodingSettings(args.height, args.preset, args.crf, args.threads)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        report_path = args.report.expanduser() if args.report is not None else None
        if report_path is not None:
            if report_path.suffix.lower() != ".json":
                raise TranscodeError("Report filename must end in .json.")
            if report_path.exists() or report_path.is_symlink():
                raise TranscodeError(f"Report already exists: {report_path}")
        report = run_sequential(args.input, args.output, settings)
        formatted = json.dumps(report, indent=2, default=str)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with report_path.open("x", encoding="utf-8") as file:
                file.write(formatted + "\n")
    except (OSError, TranscodeError, VideoInspectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(formatted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
