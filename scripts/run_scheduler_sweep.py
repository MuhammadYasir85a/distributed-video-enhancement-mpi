"""Benchmark a matched sequential/MPI matrix with new report paths."""

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.video_info import VideoInspectionError, inspect_video
from src.mpi_transcode import SCHEDULER_POLICIES, compare_speedup


ROOT = Path(__file__).resolve().parents[1]
SCHEDULERS = tuple(SCHEDULER_POLICIES)


def _run(command: list[str], log_path: Path) -> int | None:
    """Keep normal terminal output visible and archive it for profiling."""
    print(shlex.join(command), flush=True)
    cpu_percent = None
    with log_path.open("x", encoding="utf-8") as log:
        log.write(shlex.join(command) + "\n")
        log.flush()
        with subprocess.Popen(
            command, text=True, encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT,
            env={**os.environ, "LC_ALL": "C"},
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if match := re.fullmatch(r"\s*Percent of CPU this job got: (\d+)%\s*", line):
                    cpu_percent = int(match[1])
            code = process.wait()
        if code:
            raise RuntimeError(f"Benchmark exited with status {code}. See {log_path}.")
    return cpu_percent


def summary_row(report: dict, baseline: dict, report_path: Path, baseline_path: Path,
                cpu_percent: int | None) -> dict:
    """Summarize elapsed times and only calculate ratios for matching controls."""
    mpi = report.get("mpi", {})
    ranks = mpi.get("workers", [])
    workers = mpi.get("worker_count", 0)
    times = report["timings_seconds"]
    measured = compare_speedup(baseline, report) if workers else {"status": "sequential"}
    encode_speedup = measured.get("encode_only")
    end_speedup = measured.get("end_to_end")
    efficiency = encode_speedup / workers if encode_speedup is not None else None
    return {
        "scheduler": mpi.get("policy", "sequential"),
        "workers": workers,
        "mpi_ranks": mpi.get("total_ranks"),
        "ffmpeg_threads": report["settings"]["threads"],
        "target_segment_seconds": report["target_segment_seconds"],
        "actual_segment_count": report["segment_count"],
        "active_workers": sum(bool(item["assigned_segments"]) for item in ranks) if workers else None,
        "validation_mode": report["validation_mode"],
        "encode_wall_seconds": times["encode_segments"],
        "end_to_end_seconds": times["baseline_end_to_end"],
        "sequential_encode_wall_seconds": baseline["timings_seconds"]["encode_segments"],
        "sequential_end_to_end_seconds": baseline["timings_seconds"]["baseline_end_to_end"],
        "encode_speedup": encode_speedup,
        "end_to_end_speedup": end_speedup,
        "encode_efficiency_percent": efficiency * 100 if efficiency is not None else None,
        "end_to_end_efficiency_percent": 100 * end_speedup / workers if end_speedup is not None else None,
        "encode_seconds_for_80_percent_efficiency": (
            baseline["timings_seconds"]["encode_segments"] / (0.8 * workers)
            if efficiency is not None else None
        ),
        "reached_80_percent_encode_efficiency": efficiency >= 0.8 if efficiency is not None else None,
        "total_worker_idle_seconds": sum(item["idle_seconds"] for item in ranks) if ranks else None,
        "mean_worker_encode_utilization_percent": (
            100 * sum(item["busy_seconds"] for item in ranks) / (len(ranks) * times["encode_segments"])
            if ranks and times["encode_segments"] > 0 else None
        ),
        "command_cpu_percent_gnu_time": cpu_percent,
        "comparison_status": measured["status"],
        "comparison_reason": measured.get("reason"),
        "report": report_path.relative_to(ROOT).as_posix(),
        "sequential_report": baseline_path.relative_to(ROOT).as_posix(),
    }


def run_case(source: Path, output_dir: Path, report_dir: Path, args, seconds: int, threads: int):
    """Run a fresh control and every requested MPI configuration for one workload."""
    serial = report_dir / "sequential.json"
    profiler = ["/usr/bin/time", "-v"] if Path("/usr/bin/time").is_file() else []
    options = ["--segment-seconds", str(seconds), "--validation", args.validation, "--threads", str(threads)]
    serial_cpu = _run([*profiler, sys.executable, "-u", "-m", "src.sequential_segmented",
                       str(source), str(output_dir / "sequential.mp4"), *options, "--report", str(serial)],
                      output_dir / "sequential.log")
    baseline = json.loads(serial.read_text(encoding="utf-8"))
    yield summary_row(baseline, baseline, serial, serial, serial_cpu)
    for p, scheduler in product(args.workers, args.schedulers):
        name = f"{scheduler}-{p}w"
        path = report_dir / f"{name}.json"
        cpu = _run(
            [*profiler, "mpirun", "--use-hwthread-cpus", "--bind-to", "none", "-np", str(p + 1),
             sys.executable, "-u", "-m", "src.mpi_transcode", str(source),
             str(output_dir / f"{name}.mp4"), *options, "--scheduler", scheduler,
             "--sequential-report", str(serial), "--report", str(path)],
            output_dir / f"{name}.log",
        )
        report = json.loads(path.read_text(encoding="utf-8"))
        yield summary_row(report, baseline, path, serial, cpu)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=ROOT / "data/samples/reference-4k-30s.mkv")
    parser.add_argument("--label", required=True, help="new directory name for this sweep")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 6, 8])
    parser.add_argument("--schedulers", nargs="+", choices=SCHEDULERS,
                        default=["static", "block-cyclic", "dynamic", "guided"])
    parser.add_argument("--segment-seconds", nargs="+", type=int, default=[3])
    parser.add_argument("--threads", nargs="+", type=int, default=[2],
                        help="FFmpeg thread settings to sweep (default: 2)")
    parser.add_argument("--validation", choices=("strict", "fast"), default="fast")
    parser.add_argument("--allow-full", action="store_true", help="explicitly permit inputs longer than 120 seconds")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.label):
        parser.error("Label may contain letters, digits, hyphens, and underscores.")
    if any(min(values) < 1 for values in (args.segment_seconds, args.workers, args.threads)):
        parser.error("Worker counts, target segment durations, and thread settings must be positive.")
    if any(len(set(values)) != len(values)
           for values in (args.workers, args.schedulers, args.segment_seconds, args.threads)):
        parser.error("List each option value only once per dimension.")
    source = args.input.expanduser().resolve()
    output_dir = ROOT / "output/scheduler-sweeps" / args.label
    report_dir = ROOT / "results/benchmarks" / args.label

    try:
        info = inspect_video(source)
        if not args.allow_full and (info.duration_seconds is None or info.duration_seconds > 120):
            parser.error("Use a short sample, or explicitly select --allow-full.")
        if shutil.which("mpirun") is None:
            parser.error("Load Open MPI in this terminal before running the sweep.")
        if output_dir.exists() or report_dir.exists():
            parser.error("That sweep label already exists. Use a fresh label.")
        output_dir.mkdir(parents=True)
        report_dir.mkdir(parents=True)
        with (output_dir / "hardware.txt").open("x", encoding="utf-8") as environment:
            for command in (["lscpu"], ["free", "-h"], ["mpirun", "--version"]):
                subprocess.run(command, stdout=environment, stderr=subprocess.STDOUT, check=True)
        groups = list(product(args.segment_seconds, args.threads))
        with (report_dir / "summary.csv").open("x", encoding="utf-8", newline="") as file:
            writer = None
            for seconds, threads in groups:
                key = f"segments-{seconds}s-threads-{threads}" if len(groups) > 1 else ""
                case_output, case_reports = output_dir / key, report_dir / key
                if key:
                    case_output.mkdir()
                    case_reports.mkdir()
                for row in run_case(source, case_output, case_reports, args, seconds, threads):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError, VideoInspectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Completed. Reports: {report_dir}")
    print(f"Summary: {report_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
