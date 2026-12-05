"""Split H.264 MP4 or VP9 Matroska at existing video keyframes."""

import csv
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


def probe(path: Path, *options: str, fail_on_diagnostics: bool = False) -> dict:
    """Read stream or packet data needed for exact timing checks."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", *options, "-of", "json", "-i", str(path)],
            capture_output=True, check=True, encoding="utf-8", errors="replace",
        )
        if fail_on_diagnostics and result.stderr.strip():
            raise TranscodeError(f"FFprobe reported errors for {path}: {result.stderr.strip()}")
        return json.loads(result.stdout)
    except subprocess.CalledProcessError as exc:
        raise TranscodeError(f"FFprobe failed for {path}: {exc.stderr.strip()}") from exc
    except (OSError, ValueError) as exc:
        raise TranscodeError(f"Could not read FFprobe data for {path}: {exc}") from exc


def video_track(path: Path) -> dict:
    streams = probe(path, "-select_streams", "V:0", "-show_streams").get("streams", [])
    if not streams:
        raise TranscodeError(f"No video track found: {path}")
    return streams[0]


def _matroska_durations(list_path: Path, paths: list[Path], first_pts: Fraction) -> list[Fraction]:
    """Use adjacent cut timestamps so rounded packet durations do not accumulate."""
    with list_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    if not rows or len(rows) != len(paths) or any(
        len(row) != 3 or row[0] != path.name for row, path in zip(rows, paths)
    ):
        raise TranscodeError("Matroska segment list does not match the generated video files.")
    try:
        # The muxer initializes the first CSV start to zero. Use the source PTS.
        bounds = [first_pts, *(Fraction(row[1]) for row in rows[1:]), Fraction(rows[-1][2])]
    except (ValueError, ZeroDivisionError) as exc:
        raise TranscodeError("Matroska segment list contains an invalid cut timestamp.") from exc
    durations = [end - start for start, end in zip(bounds, bounds[1:])]
    if any(duration <= 0 for duration in durations):
        raise TranscodeError("Matroska segment cuts are not strictly increasing.")
    return durations


def split_video(
    source: Path, directory: Path, target_seconds: int, threads: int, *,
    verify_decode: bool = True, track: dict | None = None,
) -> list[Segment]:
    """Packet-copy keyframe segments. Transcoding callers can verify during encoding."""
    if target_seconds < 1 or threads < 1:
        raise ValueError("Target seconds and thread count must be positive.")
    directory = directory.absolute()
    if any(directory.iterdir()):
        raise TranscodeError(f"Segment working directory must be empty: {directory}")

    track = track if track is not None else video_track(source)
    time_base = Fraction(track["time_base"])
    mp4 = source.suffix.lower() == ".mp4" and track.get("codec_name") == "h264"
    matroska = source.suffix.lower() == ".mkv" and track.get("codec_name") == "vp9"
    if not (mp4 or matroska):
        raise TranscodeError("Segmentation supports H.264 in MP4 and VP9 in Matroska.")
    list_path = directory / "cuts.csv"
    input_timing = ["-copyts"] if matroska else []
    if matroska:
        extension = "mkv"
        segment_format = [
            "-segment_format", "matroska", "-segment_list_type", "csv",
            "-segment_list", str(list_path),
        ]
    else:
        extension = "mp4"
        timescale = time_base.denominator
        segment_format = [
            "-segment_format", "mp4", "-segment_format_options",
            f"video_track_timescale={timescale}:movie_timescale={timescale}",
        ]
    run_ffmpeg(
        "-v", "error", "-nostdin", "-xerror", "-n", *input_timing, "-i", str(source.absolute()),
        "-map", "0:V:0", "-c", "copy", "-map_chapters", "-1",
        "-f", "segment", "-segment_time", str(target_seconds), "-reset_timestamps", "1",
        *segment_format, str(directory / f"segment-%06d.{extension}"),
    )

    paths = sorted(directory.glob(f"segment-*.{extension}"))
    if not paths:
        raise TranscodeError("FFmpeg produced no segments.")
    mkv_durations = (
        _matroska_durations(list_path, paths, int(track.get("start_pts", 0)) * time_base)
        if matroska else None
    )
    segments = []
    for index, path in enumerate(paths):
        if path.name != f"segment-{index:06d}.{extension}":
            raise TranscodeError(f"Missing segment {index}.")
        packet = probe(
            path, "-select_streams", "V:0", "-read_intervals", "%+#1",
            "-show_entries", "packet=flags", fail_on_diagnostics=True,
        ).get("packets", [])
        if not packet or "K" not in packet[0].get("flags", ""):
            raise TranscodeError(f"Segment does not start with a keyframe: {path}")
        if mkv_durations is None:
            metadata = video_track(path)
            duration_ticks = metadata.get("duration_ts")
            if duration_ticks is None or int(duration_ticks) <= 0:
                raise TranscodeError(f"Segment has no valid duration: {path}")
            duration = int(duration_ticks) * Fraction(metadata["time_base"])
        else:
            duration = mkv_durations[index]
        if verify_decode:
            verify_decodable(path, threads)
        segments.append(Segment(index, path, duration))
    return segments
