"""Write a detailed JSON report and a flat CSV comparison table."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory


CSV_FIELDS = (
    "experiment_id", "timestamp_utc", "status", "error", "input_sha256",
    "clip_duration_seconds", "codec", "crf", "preset", "resolution", "threads",
    "pixel_format", "gop", "audio_policy", "output_size_bytes", "video_bitrate_bps",
    "output_file_bitrate_bps", "input_file_to_output_file",
    "estimated_raw_video_to_output_file", "encoding_seconds", "quality_evaluation_seconds",
    "total_seconds", "psnr_db", "ssim", "reference_resolution", "compared_frames",
    "ffmpeg_version",
)


def _csv_row(report: dict, experiment: dict) -> dict:
    settings = experiment["settings"]
    output = experiment["output"] or {}
    ratios = experiment["ratios"] or {}
    quality = experiment["quality"] or {}
    timing = experiment["timings_seconds"]
    return {
        "experiment_id": experiment["experiment_id"],
        "timestamp_utc": experiment["timestamp_utc"],
        "status": experiment["status"],
        "error": experiment["error"],
        "input_sha256": report["effective_input"]["sha256"],
        "clip_duration_seconds": report["effective_input"]["metadata"]["duration_seconds"],
        "codec": settings["codec"],
        "crf": settings["crf"],
        "preset": settings["preset"],
        "resolution": f'{settings["width"]}x{settings["height"]}',
        "threads": settings["threads"],
        "pixel_format": settings["pixel_format"],
        "gop": settings["gop"],
        "audio_policy": settings["audio_policy"],
        "output_size_bytes": output.get("file_size_bytes"),
        "video_bitrate_bps": output.get("video_bitrate_bps"),
        "output_file_bitrate_bps": experiment["output_file_bitrate_bps"],
        "input_file_to_output_file": ratios.get("input_file_to_output_file"),
        "estimated_raw_video_to_output_file": ratios.get("estimated_raw_video_to_output_file"),
        "encoding_seconds": timing["encoding"],
        "quality_evaluation_seconds": timing["quality_evaluation"],
        "total_seconds": timing["total"],
        "psnr_db": quality.get("psnr_db"),
        "ssim": quality.get("ssim"),
        "reference_resolution": quality.get("reference_resolution"),
        "compared_frames": quality.get("compared_frames"),
        "ffmpeg_version": experiment["ffmpeg_version"],
    }


def write_reports(report: dict, root: Path) -> tuple[Path, Path]:
    """Write a fresh report directory and refuse to replace an existing run."""
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / report["run_id"]
    with TemporaryDirectory(prefix=".report-", dir=root) as work:
        work = Path(work)
        json_path, csv_path = work / "report.json", work / "summary.csv"
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, default=str, allow_nan=False)
            file.write("\n")
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(_csv_row(report, row) for row in report["experiments"])
        run_dir.mkdir()
        for path in (json_path, csv_path):
            (run_dir / path.name).hardlink_to(path)
    return run_dir / "report.json", run_dir / "summary.csv"
