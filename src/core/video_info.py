"""Inspect local video files through FFprobe."""

import json
import math
import stat
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path


class VideoInspectionError(Exception):
    """A file or its FFprobe metadata could not be inspected."""


def file_sha256(path: Path) -> str:
    """Identify the exact input bytes without loading the whole video into memory."""
    digest = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class VideoInfo:
    input_path: Path
    file_size_bytes: int
    file_size_mb: float
    container_format: str | None
    duration_seconds: float | None
    video_codec: str | None
    width: int | None
    height: int | None
    resolution: str | None
    average_frame_rate: Fraction | None
    nominal_frame_rate: Fraction | None
    pixel_format: str | None
    video_bitrate_bps: int | None
    audio_codec: str | None
    audio_stream_count: int
    audio_sample_rate_hz: int | None
    audio_channels: int | None
    frame_count: int | None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value not in ("", "N/A") else None


def _integer(value: object) -> int | None:
    if type(value) not in (int, str):
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    return number if number >= 0 else None


def _seconds(value: object) -> float | None:
    if type(value) not in (int, float, str):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _frame_rate(value: object) -> Fraction | None:
    if type(value) not in (int, str):
        return None
    try:
        rate = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    return rate if rate >= 0 else None


def inspect_video(path: str | Path) -> VideoInfo:
    """Inspect the first non-cover video stream and the first audio stream."""
    path = Path(path).expanduser().absolute()
    try:
        file_stat = path.stat()
    except OSError as exc:
        raise VideoInspectionError(f"Cannot access input file {path}: {exc.strerror}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise VideoInspectionError(f"Input is not a regular file: {path}")

    command = [
        "ffprobe", "-v", "error", "-show_format", "-show_streams",
        "-of", "json", "-i", str(path),
    ]
    try:
        result = subprocess.run(
            command, check=True, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as exc:
        raise VideoInspectionError("FFprobe is not installed or is not on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip() or f"exit status {exc.returncode}"
        raise VideoInspectionError(f"FFprobe failed for {path}: {detail}") from exc
    except OSError as exc:
        raise VideoInspectionError(f"Could not run FFprobe: {exc}") from exc

    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VideoInspectionError("FFprobe returned malformed JSON.") from exc
    if not isinstance(metadata, dict):
        raise VideoInspectionError("FFprobe metadata must be a JSON object.")
    streams = metadata.get("streams", [])
    container = metadata.get("format", {})
    if (not isinstance(streams, list)
            or any(not isinstance(stream, dict)
                   or not isinstance(stream.get("disposition", {}), dict) for stream in streams)
            or not isinstance(container, dict)):
        raise VideoInspectionError("FFprobe returned an invalid streams or format section.")

    video = next((
        stream for stream in streams
        if stream.get("codec_type") == "video"
        and stream.get("disposition", {}).get("attached_pic") != 1
    ), None)
    if video is None:
        raise VideoInspectionError(f"No video stream found in {path}.")

    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    audio = audio_streams[0] if audio_streams else {}
    width, height = _integer(video.get("width")), _integer(video.get("height"))
    duration = _seconds(container.get("duration"))
    if duration is None:
        duration = _seconds(video.get("duration"))

    return VideoInfo(
        input_path=path,
        file_size_bytes=file_stat.st_size,
        file_size_mb=file_stat.st_size / 1_000_000,
        container_format=_text(container.get("format_name")),
        duration_seconds=duration,
        video_codec=_text(video.get("codec_name")),
        width=width,
        height=height,
        resolution=f"{width}x{height}" if width is not None and height is not None else None,
        average_frame_rate=_frame_rate(video.get("avg_frame_rate")),
        nominal_frame_rate=_frame_rate(video.get("r_frame_rate")),
        pixel_format=_text(video.get("pix_fmt")),
        video_bitrate_bps=_integer(video.get("bit_rate")),
        audio_codec=_text(audio.get("codec_name")),
        audio_stream_count=len(audio_streams),
        audio_sample_rate_hz=_integer(audio.get("sample_rate")),
        audio_channels=_integer(audio.get("channels")),
        frame_count=_integer(video.get("nb_frames")),
    )
