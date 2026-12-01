"""Split an MP4 video track at existing keyframes without re-encoding."""

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from src.core.transcoder import TranscodeError, run_ffmpeg, verify_decodable


@dataclass(frozen=True)
class Segment:
    """One independently decodable video segment in source order."""

    index: int
    path: Path
    duration: Fraction


def probe(path: Path, *options: str) -> dict:
    """Read stream or packet data needed for exact timing checks."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", *options, "-of", "json", "-i", str(path)],
            capture_output=True, check=True, encoding="utf-8", errors="replace",
        )
        return json.loads(result.stdout)
    except subprocess.CalledProcessError as exc:
        raise TranscodeError(f"FFprobe failed for {path}: {exc.stderr.strip()}") from exc
    except (OSError, ValueError) as exc:
        raise TranscodeError(f"Could not read FFprobe data for {path}: {exc}") from exc


def video_track(path: Path) -> dict:
    streams = probe(path, "-select_streams", "V:0", "-show_streams").get("streams", [])
    if not streams or streams[0].get("codec_name") != "h264":
        raise TranscodeError(f"Phase 3 requires an H.264 video track: {path}")
    return streams[0]


def split_video(source: Path, directory: Path, target_seconds: int, threads: int) -> list[Segment]:
    """Write video-only segments to an empty directory and verify each decodes."""
    if target_seconds < 1 or threads < 1:
        raise ValueError("Target seconds and thread count must be positive.")
    directory = directory.absolute()
    if any(directory.iterdir()):
        raise TranscodeError(f"Segment working directory must be empty: {directory}")

    track = video_track(source)
    timescale = Fraction(track["time_base"]).denominator
    run_ffmpeg(
        "-v", "error", "-nostdin", "-xerror", "-n", "-i", str(source.absolute()),
        "-map", "0:V:0", "-c", "copy", "-map_chapters", "-1",
        "-f", "segment", "-segment_time", str(target_seconds), "-reset_timestamps", "1",
        "-segment_format", "mp4", "-segment_format_options",
        f"video_track_timescale={timescale}:movie_timescale={timescale}",
        str(directory / "segment-%06d.mp4"),
    )

    segments = []
    for index, path in enumerate(sorted(directory.glob("segment-*.mp4"))):
        if path.name != f"segment-{index:06d}.mp4":
            raise TranscodeError(f"Missing segment {index}.")
        metadata = video_track(path)
        packet = probe(
            path, "-select_streams", "V:0", "-read_intervals", "%+#1",
            "-show_entries", "packet=flags",
        ).get("packets", [])
        if not packet or "K" not in packet[0].get("flags", ""):
            raise TranscodeError(f"Segment does not start with a keyframe: {path}")
        duration_ticks = metadata.get("duration_ts")
        if duration_ticks is None or int(duration_ticks) <= 0:
            raise TranscodeError(f"Segment has no valid duration: {path}")
        verify_decodable(path, threads)
        segments.append(Segment(index, path, int(duration_ticks) * Fraction(metadata["time_base"])))
    if not segments:
        raise TranscodeError("FFmpeg produced no segments.")
    return segments
