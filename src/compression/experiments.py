"""Prepare one input and run a controlled set of FFmpeg encodes."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

from src.compression.configurations import CONFIGURATIONS, CompressionConfig
from src.core.transcoder import (
    TranscodeError, build_transcode_args, ffmpeg_version, run_ffmpeg, verify_decodable,
)
from src.core.video_info import VideoInfo, VideoInspectionError, file_sha256, inspect_video
from src.sequential import validate_output


def compression_ratios(source: VideoInfo, output: VideoInfo) -> dict:
    """Compare whole-file sizes and estimate raw yuv420p bytes against the MP4."""
    ratios = {"input_file_to_output_file": source.file_size_bytes / output.file_size_bytes}
    raw_bytes = None
    if output.frame_count is not None:
        raw_bytes = output.width * output.height * 3 // 2 * output.frame_count
    ratios["estimated_raw_video_bytes"] = raw_bytes
    ratios["estimated_raw_video_to_output_file"] = (
        raw_bytes / output.file_size_bytes if raw_bytes is not None else None
    )
    return ratios


def _clip_args(source: Path, output: Path, duration: float) -> list[str]:
    # Stream copy keeps the original codec for the timed encoder's input.
    return [
        "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-n",
        "-i", str(source), "-t", f"{duration:.6f}", "-map", "0:V:0", "-map", "0:a?",
        "-map_chapters", "-1", "-c", "copy", "-f", "mp4", str(output),
    ]


def run_configuration(
    experiment_id: str, settings: CompressionConfig, source: VideoInfo,
    directory: Path, version: str, quality: bool,
) -> dict:
    """Time the experiment stages and only publish validated output."""
    start = perf_counter()
    destination = directory / f"{experiment_id}.mp4"
    result = {
        "experiment_id": experiment_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input": asdict(source),
        "settings": asdict(settings),
        "ffmpeg_version": version,
        "ffmpeg_command": None,
        "output": None,
        "output_file_bitrate_bps": None,
        "ratios": None,
        "quality": None,
        "timings_seconds": {"encoding": None, "quality_evaluation": None, "total": None},
        "status": "failed",
        "error": None,
    }
    timings = result["timings_seconds"]
    try:
        with TemporaryDirectory(prefix=".encode-", dir=directory) as work:
            staged = Path(work) / destination.name
            args = build_transcode_args(
                source.input_path, staged, settings, width=settings.width,
                codec=settings.codec, pixel_format=settings.pixel_format,
                gop=settings.gop, audio_policy=settings.audio_policy,
            )
            result["ffmpeg_command"] = ["ffmpeg", *args]
            encode_start = perf_counter()
            try:
                run_ffmpeg(*args)
            finally:
                timings["encoding"] = perf_counter() - encode_start

            output = inspect_video(staged)
            validate_output(source, output, settings, audio_policy=settings.audio_policy)
            if output.width != settings.width:
                raise TranscodeError("Output width differs from the configured width.")
            rate, expected_rate = output.average_frame_rate, source.average_frame_rate
            if not rate or not expected_rate or not source.duration_seconds:
                raise TranscodeError("Input or output frame rate or source duration is unavailable.")
            # Container rounding can slightly change the reported average frame rate.
            if abs(rate - expected_rate) > 1 / source.duration_seconds:
                raise TranscodeError("Output average frame rate differs by more than one frame per clip.")
            verify_decodable(staged, settings.threads)
            result["output_file_bitrate_bps"] = round(
                output.file_size_bytes * 8 / output.duration_seconds
            )
            result["ratios"] = compression_ratios(source, output)
            if quality:
                from src.compression.quality_metrics import evaluate_quality

                quality_start = perf_counter()
                try:
                    result["quality"] = asdict(evaluate_quality(source, output, settings))
                finally:
                    timings["quality_evaluation"] = perf_counter() - quality_start
            destination.hardlink_to(staged)
            result["output"] = asdict(replace(output, input_path=destination))
        result["status"] = "success"
    except (OSError, TranscodeError, VideoInspectionError) as exc:
        result["error"] = str(exc)
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        result["error"] = "Interrupted by the user."
    timings["total"] = perf_counter() - start
    return result


def run_experiments(
    source_path: Path, output_dir: Path, experiment_ids: list[str], *,
    duration: float | None = None, quality: bool = False,
) -> dict:
    """Run every requested configuration against the same validated input."""
    if not experiment_ids or len(set(experiment_ids)) != len(experiment_ids):
        raise ValueError("Select at least one experiment and list each ID only once.")
    if any(key not in CONFIGURATIONS for key in experiment_ids):
        raise ValueError("Unknown experiment ID.")
    if duration is not None and (not isfinite(duration) or round(duration, 6) <= 0):
        raise ValueError("Clip duration must be finite and at least one microsecond.")

    setup_start = perf_counter()
    source = inspect_video(source_path.expanduser().resolve())
    source_hash = file_sha256(source.input_path)
    version = ffmpeg_version()
    if duration is not None and source.duration_seconds is not None and duration > source.duration_seconds:
        raise ValueError("Clip duration exceeds the source video duration.")

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="run-", dir=output_dir))
    extraction_seconds = None
    extraction_command = None
    with TemporaryDirectory(prefix=".source-", dir=directory) as work:
        if duration is not None:
            clip = Path(work) / "input-clip.mp4"
            args = _clip_args(source.input_path, clip, duration)
            extraction_command = ["ffmpeg", *args]
            extraction_start = perf_counter()
            run_ffmpeg(*args)
            extraction_seconds = perf_counter() - extraction_start
            effective = inspect_video(clip)
            if (not effective.duration_seconds or effective.duration_seconds > duration + 0.25
                    or effective.audio_stream_count != source.audio_stream_count):
                raise TranscodeError("Prepared clip has an unexpected duration or audio stream count.")
            effective_hash = file_sha256(clip)
        else:
            effective, effective_hash = source, source_hash
        setup_seconds = perf_counter() - setup_start
        results = []
        for key in experiment_ids:
            result = run_configuration(key, CONFIGURATIONS[key], effective, directory, version, quality)
            results.append(result)
            if result["status"] == "interrupted":
                break

    return {
        "schema_version": 1,
        "run_id": directory.name,
        "output_directory": directory,
        "source": {"metadata": asdict(source), "sha256": source_hash},
        "effective_input": {"metadata": asdict(effective), "sha256": effective_hash,
                            "temporary_clip": duration is not None},
        "preparation": {
            "requested_clip_seconds": duration, "clip_extraction_seconds": extraction_seconds,
            "clip_extraction_command": extraction_command, "shared_setup_seconds": setup_seconds,
            "included_in_per_experiment_times": False,
        },
        "quality_requested": quality,
        "selected_experiments": experiment_ids,
        "experiments": results,
    }
