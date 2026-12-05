"""Shared FFmpeg settings and single-file transcoding."""

import subprocess
from dataclasses import dataclass
from pathlib import Path


class TranscodeError(Exception):
    """FFmpeg could not transcode or validate a video."""


PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)


@dataclass(frozen=True)
class EncodingSettings:
    height: int = 720
    preset: str = "veryfast"
    crf: int = 23
    threads: int = 2

    def __post_init__(self) -> None:
        if self.height < 2 or self.height % 2:
            raise ValueError("Height must be a positive even integer.")
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown libx264 preset: {self.preset}")
        if not 0 <= self.crf <= 51:
            raise ValueError("CRF must be between 0 and 51.")
        if self.threads < 1:
            raise ValueError("Thread count must be positive.")


def run_ffmpeg(*args: str, include_stderr: bool = False) -> str:
    """Run FFmpeg, optionally including its diagnostic log in the result."""
    try:
        result = subprocess.run(
            ["ffmpeg", *args], check=True, capture_output=True,
            encoding="utf-8", errors="replace",
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or f"exit status {exc.returncode}"
        raise TranscodeError(f"FFmpeg failed: {detail}") from exc
    except OSError as exc:
        raise TranscodeError(f"Could not run FFmpeg: {exc}") from exc
    return result.stdout + "\n" + result.stderr if include_stderr else result.stdout


def ffmpeg_version() -> str:
    """Return the build's version line for experiment records."""
    return run_ffmpeg("-version").splitlines()[0]


def scale_filter(width: int | None, height: int, pixel_format: str) -> str:
    """Use one scale and format recipe for encoding and reference preparation."""
    return f"scale={-2 if width is None else width}:{height},format={pixel_format}"


def build_transcode_args(
    source: Path, destination: Path, settings: EncodingSettings, *,
    width: int | None = None, codec: str = "libx264", pixel_format: str = "yuv420p",
    gop: int | None = None, audio_policy: str = "aac",
) -> list[str]:
    """Build MP4 encoding arguments relative to the FFmpeg executable."""
    threads = str(settings.threads)
    audio = (
        ["-map", "0:a?", "-c:a", "aac", "-b:a", "128k", "-threads:a", threads]
        if audio_policy == "aac" else ["-an"]
    )
    keyframes = [] if gop is None else ["-g", str(gop)]
    return [
        "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-n",
        "-filter_threads", threads, "-threads", threads, "-i", str(source),
        "-map", "0:V:0", *audio,
        "-vf", scale_filter(width, settings.height, pixel_format), "-fps_mode", "passthrough",
        "-c:v", codec, "-pix_fmt", pixel_format, "-preset", settings.preset,
        "-crf", str(settings.crf), "-threads:v", threads,
        *keyframes,
        "-map_chapters", "-1", "-f", "mp4", str(destination),
    ]


def transcode_video(source: Path, destination: Path, settings: EncodingSettings) -> None:
    """Encode one video stream and all audio streams to a new MP4 file."""
    run_ffmpeg(*build_transcode_args(source, destination, settings))


def verify_decodable(path: Path, threads: int) -> None:
    """Decode the entire output and fail on decoding errors."""
    run_ffmpeg(
        "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        "-threads", str(threads), "-i", str(path),
        "-map", "0:V:0", "-map", "0:a?", "-f", "null", "-",
    )
