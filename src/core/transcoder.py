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


def run_ffmpeg(*args: str) -> str:
    """Run FFmpeg with checked status and return its standard output."""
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
    return result.stdout


def ffmpeg_version() -> str:
    """Return the build's version line for experiment records."""
    return run_ffmpeg("-version").splitlines()[0]


def transcode_video(source: Path, destination: Path, settings: EncodingSettings) -> None:
    """Encode one video stream and all audio streams to a new MP4 file."""
    threads = str(settings.threads)
    run_ffmpeg(
        "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-n",
        "-filter_threads", threads, "-threads", threads, "-i", str(source),
        "-map", "0:V:0", "-map", "0:a?",
        "-vf", f"scale=-2:{settings.height}", "-fps_mode", "passthrough",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", settings.preset,
        "-crf", str(settings.crf), "-threads:v", threads,
        "-c:a", "aac", "-b:a", "128k", "-threads:a", threads,
        "-map_chapters", "-1", "-f", "mp4", str(destination),
    )


def verify_decodable(path: Path, threads: int) -> None:
    """Decode the entire output and fail on decoding errors."""
    run_ffmpeg(
        "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        "-threads", str(threads), "-i", str(path),
        "-map", "0:V:0", "-map", "0:a?", "-f", "null", "-",
    )
