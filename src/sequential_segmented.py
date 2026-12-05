"""Encode keyframe-aligned video segments sequentially for a fair MPI baseline."""

import argparse
import csv
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.compression.configurations import CONFIGURATIONS, CompressionConfig
from src.compression.quality_metrics import compare_frame_timelines, evaluate_quality
from src.core.merger import concatenate_segments
from src.core.segment_cache import prepare_segments
from src.core.segmenter import Segment, probe, video_track
from src.core.transcoder import (
    TranscodeError, build_transcode_args, ffmpeg_version, run_ffmpeg,
)
from src.core.validation import (
    decoded_media, validate_decoded_audio, validate_fast, validate_output_duration, validate_output_format,
)
from src.core.video_info import VideoInfo, VideoInspectionError, file_sha256, inspect_video


@dataclass(frozen=True)
class EncodedSegment:
    segment: Segment
    seconds: float
    worker_rank: int | None = None
    started_after_dispatch_seconds: float | None = None
    finished_after_dispatch_seconds: float | None = None
    dispatched_after_dispatch_seconds: float | None = None
    chunk_id: int | None = None


def encode_segment(segment: Segment, directory: Path, settings: CompressionConfig) -> Segment:
    """Encode one video-only task and carry forward its source timeline duration."""
    destination = directory / segment.path.with_suffix(".mp4").name
    args = build_transcode_args(
        segment.path, destination, settings, width=settings.width, codec=settings.codec,
        pixel_format=settings.pixel_format, gop=settings.gop, audio_policy="drop",
    )
    # Retain the segment's original time base instead of rounding to nominal FPS.
    run_ffmpeg(*args[:-1], "-enc_time_base:v", "demux", args[-1])
    return replace(segment, path=destination)


def _encode_sequential(
    segments: list[Segment], directory: Path, settings: CompressionConfig,
) -> list[EncodedSegment]:
    results = []
    for segment in segments:
        started = perf_counter()
        encoded = encode_segment(segment, directory, settings)
        results.append(EncodedSegment(encoded, perf_counter() - started))
    return results


def _encoded_packets(path: Path) -> tuple[tuple, list[str]]:
    """Read the concat compatibility fields and packet order in one probe."""
    data = probe(
        path, "-select_streams", "V:0", "-show_streams", "-show_packets",
        "-show_data_hash", "sha256", "-show_entries",
        "stream=codec_name,width,height,pix_fmt,sample_aspect_ratio,time_base,extradata_hash:"
        "packet=flags,data_hash", fail_on_diagnostics=True,
    )
    streams, packets = data.get("streams", []), data.get("packets", [])
    if len(streams) != 1 or not packets or "K" not in packets[0].get("flags", ""):
        raise TranscodeError(f"Expected an encoded video starting with a keyframe: {path}")
    signature = tuple(streams[0].get(field) for field in (
        "codec_name", "width", "height", "pix_fmt", "sample_aspect_ratio", "time_base", "extradata_hash",
    ))
    hashes = [packet.get("data_hash") for packet in packets]
    if not signature[-1] or not all(hashes):
        raise TranscodeError(f"Could not verify encoded video packet content: {path}")
    return signature, hashes


def _validate_segments(
    encoded: list[Segment], settings: CompressionConfig, rows: list[dict],
) -> list[str]:
    expected_format = ("h264", settings.width, settings.height, settings.pixel_format)
    signature = None
    ordered_packets = []
    for segment, row in zip(encoded, rows):
        current, hashes = _encoded_packets(segment.path)
        if current[:4] != expected_format or (signature is not None and current != signature):
            raise TranscodeError(f"Segment {segment.index} has incompatible encoding parameters.")
        signature = current
        row["encoded_video_packets"] = len(hashes)
        ordered_packets.extend(hashes)
    return ordered_packets


def _validate_output(
    source: VideoInfo, output: VideoInfo, expected_packets: list[str], threads: int, *,
    audio_policy: str, validation_mode: str,
) -> dict:
    validate_output_duration(source, output)
    _, actual_packets = _encoded_packets(output.input_path)
    if actual_packets != expected_packets:
        raise TranscodeError("Reconstruction changed the content or order of encoded video packets.")
    checks = {"status": "passed", "encoded_packet_order": "passed", "segment_completeness": "passed",
              "output_stream_properties": "passed", "duration": "passed"}
    if validation_mode == "fast":
        return {**checks, **validate_fast(source, output, audio_policy, len(expected_packets))}
    source_frames, source_audio = decoded_media(source.input_path, threads)
    output_frames, output_audio = decoded_media(output.input_path, threads)
    frame_count = compare_frame_timelines(source_frames, output_frames, preserve_start=True)
    audio_check = validate_decoded_audio(source, output, source_audio, output_audio, audio_policy)
    checks[audio_check] = "passed"
    return {**checks, "decoded_frame_timeline": "passed", "full_output_decode": "passed",
            "validated_video_frames": frame_count}


def run_sequential_segmented(
    source: Path, output: Path, target_seconds: int = 60, *,
    settings: CompressionConfig = CONFIGURATIONS["B"], quality: bool = False,
    validation_mode: str = "strict", cache_dir: Path | None = None,
) -> dict:
    """Split, encode one segment at a time, concatenate, validate, and publish."""
    return run_segmented_pipeline(
        source, output, target_seconds, encode_tasks=_encode_sequential,
        settings=settings, quality=quality, validation_mode=validation_mode, cache_dir=cache_dir,
    )


def run_segmented_pipeline(
    source: Path, output: Path, target_seconds: int, *,
    encode_tasks: Callable[[list[Segment], Path, CompressionConfig], list[EncodedSegment]],
    settings: CompressionConfig = CONFIGURATIONS["B"], quality: bool = False,
    validation_mode: str = "strict", cache_dir: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Share every processing stage except task execution between serial and MPI."""
    started = perf_counter()
    source = source.expanduser().resolve()
    output = output.expanduser().absolute()
    if not source.is_file():
        raise TranscodeError(f"Input file does not exist or is not a regular file: {source}")
    if source.suffix.lower() not in (".mp4", ".mkv"):
        raise TranscodeError(f"Expected H.264 MP4 or VP9 Matroska input: {source}")
    if output.suffix.lower() != ".mp4" or output.exists() or output.is_symlink():
        raise TranscodeError(f"Expected a new MP4 output path: {output}")
    if target_seconds < 1:
        raise ValueError("Target segment duration must be positive.")
    if validation_mode not in ("strict", "fast"):
        raise ValueError("Validation must be strict or fast.")
    source_info = inspect_video(source)
    source_checksum = file_sha256(source)
    source_track = video_track(source)
    audio_policy = "aac" if source.suffix.lower() == ".mkv" else "copy"
    version = ffmpeg_version()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sequential-segments-", dir=output.parent) as work:
        work = Path(work)
        split_dir, encode_dir = work / "input", work / "encoded"
        split_dir.mkdir()
        encode_dir.mkdir()

        if log is not None:
            log("Preparing segments")
        split_start = perf_counter()
        segments, cache = prepare_segments(
            source, split_dir, target_seconds, settings.threads, source_sha256=source_checksum,
            ffmpeg_version=version, track=source_track, cache_dir=cache_dir,
        )
        split_end = perf_counter()
        completed = sorted(
            encode_tasks(segments, encode_dir, settings), key=lambda result: result.segment.index,
        )
        if [result.segment.index for result in completed] != [segment.index for segment in segments]:
            raise TranscodeError("Encoding results contain a missing, duplicate, or unexpected segment.")
        encoded = [result.segment for result in completed]
        rows = []
        offset = Fraction()
        for segment, result in zip(segments, completed):
            encoded_segment = result.segment
            expected_path = encode_dir / segment.path.with_suffix(".mp4").name
            if encoded_segment.path != expected_path or encoded_segment.duration != segment.duration:
                raise TranscodeError(f"Unexpected output path or duration for segment {segment.index}.")
            row = {
                "segment_index": segment.index,
                "start_seconds_from_first_frame": float(offset),
                "source_duration_seconds": float(segment.duration),
                "source_duration_exact": str(segment.duration),
                "source_size_bytes": segment.path.stat().st_size,
                "encoded_size_bytes": encoded_segment.path.stat().st_size,
                "encoding_seconds": result.seconds,
            }
            if result.worker_rank is not None:
                row.update({
                    "worker_rank": result.worker_rank,
                    "dispatched_after_dispatch_seconds": result.dispatched_after_dispatch_seconds,
                    "started_after_dispatch_seconds": result.started_after_dispatch_seconds,
                    "finished_after_dispatch_seconds": result.finished_after_dispatch_seconds,
                })
                if result.chunk_id is not None:
                    row["chunk_id"] = result.chunk_id
            rows.append(row)
            offset += segment.duration
        encode_end = perf_counter()

        expected_packets = _validate_segments(encoded, settings, rows)
        checked_segments = perf_counter()
        if log is not None:
            log("Merging encoded segments in source order")
        staged = work / "reconstructed.mp4"
        concatenate_segments(
            source, encoded, staged, audio_policy=audio_policy, threads=settings.threads,
            source_track=source_track,
        )
        merged = perf_counter()
        output_info = inspect_video(staged)
        validate_output_format(output_info, settings.width, settings.height, settings.pixel_format)
        checks = _validate_output(
            source_info, output_info, expected_packets, settings.threads,
            audio_policy=audio_policy, validation_mode=validation_mode,
        )
        validated = perf_counter()
        if log is not None:
            detail = (f'{checks["validated_video_frames"]} decoded video frames'
                      if validation_mode == "strict" else "packet and stream checks")
            log(f"Validation PASSED ({validation_mode}, {detail})")

        metrics, quality_seconds = None, None
        if quality:
            metrics = asdict(evaluate_quality(source_info, output_info, settings))
            quality_seconds = perf_counter() - validated
        output.hardlink_to(staged)
    finished = perf_counter()

    return {
        "schema_version": 1,
        "mode": "sequential_segmented",
        "timing_scope": "segmented_setup_through_validation_v2",
        "ffmpeg_version": version,
        "settings": {**asdict(settings),
                     "audio_policy": "encode_aac_once_128k" if audio_policy == "aac" else "copy_source_once",
                     "frame_rate_policy": "preserve_source_timestamps",
                     "encoder_video_time_base": "demux"},
        "target_segment_seconds": target_seconds,
        "validation_mode": validation_mode,
        "segmentation_cache": cache,
        "segment_count": len(rows),
        "segments": rows,
        "input": asdict(source_info),
        "input_sha256": source_checksum,
        "output": asdict(replace(output_info, input_path=output)),
        "compression": {
            "input_file_to_output_file_ratio": source_info.file_size_bytes / output_info.file_size_bytes,
            "file_size_reduction_percent": (1 - output_info.file_size_bytes / source_info.file_size_bytes) * 100,
        },
        "validation": checks,
        "quality": metrics,
        "timings_seconds": {
            "setup": split_start - started,
            "split_and_verify_source_segments": split_end - split_start,
            "encode_segments": encode_end - split_end,
            "sum_of_segment_encode_times": sum(row["encoding_seconds"] for row in rows),
            "validate_encoded_segments": checked_segments - encode_end,
            "merge": merged - checked_segments,
            "validate_output": validated - merged,
            "baseline_end_to_end": validated - started,
            "quality_evaluation": quality_seconds,
            "workflow_total": finished - started,
        },
    }


def prepare_report_paths(output: Path, report_path: Path | None) -> tuple[Path, Path]:
    json_path = (report_path or output.with_suffix(".json")).expanduser().absolute()
    csv_path = json_path.with_suffix(".segments.csv")
    if json_path.suffix.lower() != ".json":
        raise ValueError("Report filename must end in .json.")
    for path in (json_path, csv_path):
        if path.exists() or path.is_symlink():
            raise TranscodeError(f"Report already exists: {path}")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    return json_path, csv_path


def write_segment_reports(report: dict, json_path: Path, csv_path: Path) -> None:
    with json_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=str, allow_nan=False)
        file.write("\n")
    with csv_path.open("x", encoding="utf-8", newline="") as file:
        rows = report["segments"]
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--segment-seconds", default=60, type=int, help="target keyframe split interval")
    parser.add_argument("--threads", default=CONFIGURATIONS["B"].threads, type=int,
                        help="FFmpeg thread setting for each encode (default: %(default)s)")
    parser.add_argument("--quality", action="store_true", help="measure output PSNR and SSIM")
    parser.add_argument("--validation", choices=("strict", "fast"), default="strict")
    parser.add_argument("--segment-cache", type=Path, help="opt-in directory for packet-copy segments")
    parser.add_argument("--report", type=Path, help="JSON path (defaults to the output name with .json)")
    args = parser.parse_args()
    if args.segment_seconds < 1:
        parser.error("Target segment duration must be positive.")
    if args.threads < 1:
        parser.error("FFmpeg thread setting must be positive.")

    try:
        json_path, csv_path = prepare_report_paths(args.output, args.report)
        print(f"Encoding one segment at a time (target {args.segment_seconds}s)...", flush=True)
        report = run_sequential_segmented(
            args.input, args.output, args.segment_seconds, quality=args.quality,
            validation_mode=args.validation, cache_dir=args.segment_cache,
            settings=replace(CONFIGURATIONS["B"], threads=args.threads),
        )
        write_segment_reports(report, json_path, csv_path)
    except (OSError, ValueError, TranscodeError, VideoInspectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted by the user.", file=sys.stderr)
        return 130

    print(f'Segments: {report["segment_count"]}')
    print(f'Validated baseline: {report["timings_seconds"]["baseline_end_to_end"]:.3f} s')
    print(f'Video: {report["output"]["input_path"]}')
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
