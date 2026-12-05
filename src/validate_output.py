"""Independently validate the existing output of a segmented benchmark."""

import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from time import perf_counter

from src.compression.quality_metrics import compare_frame_timelines
from src.core.transcoder import TranscodeError
from src.core.validation import (
    decoded_media, validate_decoded_audio, validate_output_duration, validate_output_format,
)
from src.core.video_info import VideoInspectionError, file_sha256, inspect_video


CHECKS = (
    "benchmark_settings", "source_identity", "output_file_size", "output_stream_properties",
    "expected_duration", "full_output_decode", "decoded_video_frame_count", "full_source_decode",
    "decoded_frame_timeline", "audio_timing_and_continuity",
)
VALIDATION_ERRORS = (TranscodeError, VideoInspectionError, OSError, KeyError, TypeError, ValueError)


@contextmanager
def _check(validation: dict, name: str, log):
    result = validation["checks"][name]
    started = perf_counter()
    try:
        if log is not None:
            log(f"Checking {name.replace('_', ' ')}...")
        yield
    except VALIDATION_ERRORS as exc:
        result.update(status="failed", error=str(exc))
        validation["failure"] = {"check": name, "error": str(exc)}
        raise
    else:
        result["status"] = "passed"
    finally:
        result["elapsed_seconds"] = perf_counter() - started


def validate_benchmark_output(
    benchmark_path: Path, *, expected_frames: int | None = None,
    threads: int | None = None, log=None,
) -> dict:
    """Run read-only checks and return separate, timed evidence even on failure."""
    started = perf_counter()
    benchmark_path = benchmark_path.expanduser().resolve()
    validation = {"status": "failed", "checks": {name: {"status": "not_run"} for name in CHECKS}}
    report = {
        "schema_version": 1,
        "mode": "independent_strict_validation",
        "validation_mode": "strict",
        "benchmark_report": benchmark_path,
        "validation": validation,
    }
    try:
        with _check(validation, "benchmark_settings", log):
            contents = benchmark_path.read_bytes()
            report["benchmark_report_sha256"] = sha256(contents).hexdigest()
            benchmark = json.loads(contents)
            if not isinstance(benchmark, dict) or benchmark.get("mode") not in (
                "mpi_segmented", "sequential_segmented",
            ):
                raise TranscodeError("Expected a segmented MPI or sequential benchmark report.")
            settings = benchmark["settings"]
            audio_policy = {"encode_aac_once_128k": "aac", "copy_source_once": "copy"}[settings["audio_policy"]]
            threads = settings["threads"] if threads is None else threads
            if type(threads) is not int or threads < 1:
                raise TranscodeError("Decoder thread count must be a positive integer.")
            segment_counts = [item["encoded_video_packets"] for item in benchmark["segments"]]
            if (
                not segment_counts or len(segment_counts) != benchmark["segment_count"]
                or any(type(count) is not int or count < 1 for count in segment_counts)
            ):
                raise TranscodeError("Benchmark is missing valid segment packet counts.")
            recorded_frames = sum(segment_counts)
            if expected_frames is not None and expected_frames != recorded_frames:
                raise TranscodeError(
                    f"Expected {expected_frames:,} frames, but the benchmark records "
                    f"{recorded_frames:,} encoded video packets."
                )
            expected_frames = recorded_frames
            source_path = Path(benchmark["input"]["input_path"]).expanduser().resolve()
            output_path = Path(benchmark["output"]["input_path"]).expanduser().resolve()
            report.update(
                source_path=source_path, output_path=output_path, expected_video_frames=expected_frames,
                expected_output_duration_seconds=benchmark["output"]["duration_seconds"],
                decoder_threads=threads, audio_policy=settings["audio_policy"],
            )

        with _check(validation, "source_identity", log):
            source = inspect_video(source_path)
            report["source"] = asdict(source)
            report["source_sha256"] = file_sha256(source_path)
            if report["source_sha256"] != benchmark["input_sha256"]:
                raise TranscodeError(f"Source SHA-256 does not match the benchmark: {source_path}")

        with _check(validation, "output_file_size", log):
            size = output_path.stat().st_size
            expected_size = benchmark["output"]["file_size_bytes"]
            if size != expected_size:
                raise TranscodeError(f"Expected {expected_size:,} output bytes, found {size:,}.")

        with _check(validation, "output_stream_properties", log):
            output = inspect_video(output_path)
            report["output"] = asdict(output)
            validate_output_format(output, settings["width"], settings["height"], settings["pixel_format"])
            for field in ("audio_stream_count", "audio_codec", "audio_sample_rate_hz", "audio_channels"):
                actual, expected = getattr(output, field), benchmark["output"][field]
                if actual != expected:
                    raise TranscodeError(f"Output {field} is {actual}, expected {expected}.")

        with _check(validation, "expected_duration", log):
            validate_output_duration(source, output)
            expected = report["expected_output_duration_seconds"]
            if expected is None or not isclose(output.duration_seconds, expected, rel_tol=0, abs_tol=0.001):
                raise TranscodeError(
                    f"Output duration is {output.duration_seconds} s, expected {expected} s within 1 ms."
                )

        with _check(validation, "full_output_decode", log):
            output_frames, output_audio = decoded_media(output_path, threads)
            report["decoded_output_video_frames"] = len(output_frames[1])
            report["decoded_output_audio"] = [asdict(track) for track in output_audio]

        with _check(validation, "decoded_video_frame_count", log):
            actual = report["decoded_output_video_frames"]
            if actual != expected_frames:
                raise TranscodeError(f"Expected {expected_frames:,} decoded video frames, found {actual:,}.")

        with _check(validation, "full_source_decode", log):
            source_frames, source_audio = decoded_media(source_path, threads)
            report["decoded_source_video_frames"] = len(source_frames[1])
            report["decoded_source_audio"] = [asdict(track) for track in source_audio]

        with _check(validation, "decoded_frame_timeline", log):
            compare_frame_timelines(source_frames, output_frames, preserve_start=True)

        with _check(validation, "audio_timing_and_continuity", log):
            method = validate_decoded_audio(source, output, source_audio, output_audio, audio_policy)
            validation["checks"]["audio_timing_and_continuity"]["method"] = method
    except VALIDATION_ERRORS:
        pass  # The failing check records the error. Later checks retain their initial status.
    else:
        validation.update(status="passed", validated_video_frames=expected_frames)
    report["validation_elapsed_seconds"] = perf_counter() - started
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True, help="new strict-validation JSON path")
    parser.add_argument("--expected-frames", type=int, help="assert the expected frame count explicitly")
    parser.add_argument("--threads", type=int, help="decode thread setting (defaults to the benchmark setting)")
    args = parser.parse_args(argv)
    destination = args.report.expanduser().absolute()
    if destination.suffix.lower() != ".json" or destination.exists() or destination.is_symlink():
        parser.error(f"Expected a new JSON report path: {destination}")
    if args.expected_frames is not None and args.expected_frames < 1:
        parser.error("Expected frame count must be positive.")
    report = validate_benchmark_output(
        args.benchmark_report, expected_frames=args.expected_frames, threads=args.threads,
        log=lambda message: print(message, flush=True),
    )
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as file:
            json.dump(report, file, default=str, indent=2, allow_nan=False)
            file.write("\n")
    except OSError as exc:
        print(f"Could not write strict-validation report: {exc}", file=sys.stderr)
        return 1
    print(f"Strict-validation report: {destination}")
    validation = report["validation"]
    if validation["status"] != "passed":
        failure = validation["failure"]
        print(f"Strict validation FAILED ({failure['check']}): {failure['error']}", file=sys.stderr)
        return 1
    print(
        f"Strict validation PASSED ({validation['validated_video_frames']:,} decoded video frames) "
        f"in {report['validation_elapsed_seconds']:.3f} s."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
