"""Measure workload inflation and worker imbalance from a matched benchmark pair."""

import argparse
import csv
import json
import shlex
import sys
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mpi_transcode import compare_speedup
from src.mpi.scheduling import simulate_list_makespan


TIME_FIELDS = {
    "Percent of CPU this job got": ("cpu_percent", int),
    "User time (seconds)": ("user_cpu_seconds", float),
    "System time (seconds)": ("system_cpu_seconds", float),
    "Voluntary context switches": ("voluntary_context_switches", int),
    "Involuntary context switches": ("involuntary_context_switches", int),
}
SERIAL_STAGES = (
    "setup", "split_and_verify_source_segments", "validate_encoded_segments", "merge", "validate_output",
)


def read_time_log(path: Path, report_path: Path) -> dict:
    """Read whole-command GNU time evidence from the log for this exact report."""
    command, *lines = path.read_text(encoding="utf-8").splitlines()
    args = shlex.split(command)
    if "--report" not in args or Path(args[args.index("--report") + 1]).resolve() != report_path.resolve():
        raise ValueError(f"Log references a different benchmark report: {path}")
    fields = dict(line.strip().split(": ", 1) for line in lines if ": " in line)
    if fields.get("Exit status") != "0" or any(label not in fields for label in TIME_FIELDS):
        raise ValueError(f"Log lacks complete successful GNU time measurements: {path}")
    result = {key: cast(fields[label].removesuffix("%")) for label, (key, cast) in TIME_FIELDS.items()}
    if any(not isfinite(value) or value < 0 for value in result.values()):
        raise ValueError(f"Log contains invalid resource measurements: {path}")
    cpu_seconds = result["user_cpu_seconds"] + result["system_cpu_seconds"]
    result["total_cpu_seconds"] = cpu_seconds
    result["involuntary_switches_per_cpu_second"] = (
        result["involuntary_context_switches"] / cpu_seconds if cpu_seconds else None
    )
    result["log"] = str(path.resolve())
    return result


def _compare_segments(sequential: dict, parallel: dict, makespan: float) -> list[dict]:
    rows = []
    before, after = sequential["segments"], parallel["segments"]
    if len(before) != sequential["segment_count"]:
        raise ValueError("Reported segment count does not match the segment rows.")
    for index, (serial, mpi) in enumerate(zip(before, after)):
        if serial["segment_index"] != index:
            raise ValueError("Expected one row per segment in source order.")
        packets = serial["encoded_video_packets"]
        if (type(packets) is not int or packets < 1 or packets != mpi["encoded_video_packets"]
                or serial["start_seconds_from_first_frame"] != mpi["start_seconds_from_first_frame"]):
            raise ValueError(f"The start timestamp or encoded packet count differs for segment {index}.")
        sequential_seconds, parallel_seconds = serial["encoding_seconds"], mpi["encoding_seconds"]
        dispatched = mpi["dispatched_after_dispatch_seconds"]
        started, finished = mpi["started_after_dispatch_seconds"], mpi["finished_after_dispatch_seconds"]
        if (not all(isfinite(value) for value in (sequential_seconds, parallel_seconds, dispatched, started, finished))
                or min(sequential_seconds, parallel_seconds) <= 0
                or not 0 <= dispatched <= started < finished <= makespan
                or not isclose(finished - started, parallel_seconds, abs_tol=1e-6)):
            raise ValueError(f"Invalid encoding times for segment {index}.")
        rows.append({
            "segment_index": index,
            "source_start_seconds": serial["start_seconds_from_first_frame"],
            "source_duration_exact": serial["source_duration_exact"],
            "source_size_bytes": serial["source_size_bytes"],
            "encoded_video_packets": packets,
            "worker_rank": mpi["worker_rank"],
            "sequential_encoding_seconds": sequential_seconds,
            "mpi_encoding_seconds": parallel_seconds,
            "slowdown_ratio": parallel_seconds / sequential_seconds,
            "extra_encoding_seconds": parallel_seconds - sequential_seconds,
            "dispatch_seconds": dispatched,
            "start_seconds": started,
            "finish_seconds": finished,
            "dispatch_to_start_seconds": started - dispatched,
        })
    return rows


def _workers(rows: list[dict], mpi: dict, makespan: float) -> list[dict]:
    by_rank = defaultdict(list)
    for row in rows:
        by_rank[row["worker_rank"]].append(row)
    workers = []
    seen = set()
    for entry in sorted(mpi["workers"], key=lambda worker: worker["rank"]):
        rank = entry["rank"]
        assigned = sorted(by_rank.pop(rank, []), key=lambda row: row["start_seconds"])
        ids = sorted(row["segment_index"] for row in assigned)
        busy = sum(row["mpi_encoding_seconds"] for row in assigned)
        idle = max(0.0, makespan - busy)
        if (rank in seen or ids != sorted(entry["assigned_segments"]) or ids != sorted(entry["completed_segments"])
                or not isclose(busy, entry["encoding_seconds"], abs_tol=1e-6)
                or not isclose(idle, entry["idle_seconds"], abs_tol=1e-6)
                or any(a["finish_seconds"] > b["start_seconds"] for a, b in zip(assigned, assigned[1:]))):
            raise ValueError(f"Inconsistent assignments or times for worker rank {rank}.")
        seen.add(rank)
        first = assigned[0]["start_seconds"] if assigned else None
        last = assigned[-1]["finish_seconds"] if assigned else None
        workers.append({
            "rank": rank,
            "segment_ids": [row["segment_index"] for row in assigned],
            "sequential_work_seconds": sum(row["sequential_encoding_seconds"] for row in assigned),
            "busy_seconds": busy,
            "idle_seconds": idle,
            "first_start_seconds": first,
            "last_finish_seconds": last,
            "between_encodes_seconds": (
                sum(b["start_seconds"] - a["finish_seconds"] for a, b in zip(assigned, assigned[1:]))
            ),
            "idle_after_last_finish_seconds": makespan - last if last is not None else None,
        })
    if by_rank or seen != set(range(1, mpi["worker_count"] + 1)):
        raise ValueError("Expected each MPI worker rank and complete segment ownership.")
    return workers


def diagnose(sequential: dict, parallel: dict) -> tuple[dict, list[dict]]:
    if parallel.get("mode") != "mpi_segmented" or any(
        report.get("validation", {}).get("status") != "passed" for report in (sequential, parallel)
    ):
        raise ValueError("Expected successful sequential and MPI benchmark reports.")
    speedup = compare_speedup(sequential, parallel)
    if speedup["status"] != "available":
        raise ValueError(speedup["reason"])
    mpi = parallel["mpi"]
    count = mpi["worker_count"]
    if type(count) is not int or count < 1 or mpi["total_ranks"] != count + 1:
        raise ValueError("Invalid MPI worker count.")
    serial, measured = sequential["timings_seconds"], parallel["timings_seconds"]
    serial_wall, makespan = serial["encode_segments"], measured["encode_segments"]
    rows = _compare_segments(sequential, parallel, makespan)
    if not rows:
        raise ValueError("The benchmark pair must contain at least one segment.")
    workers = _workers(rows, mpi, makespan)
    active = [row for row in workers if row["last_finish_seconds"] is not None]
    critical = max(active, key=lambda row: row["last_finish_seconds"])
    busiest = max(workers, key=lambda row: row["busy_seconds"])
    serial_work = sum(row["sequential_encoding_seconds"] for row in rows)
    parallel_work = sum(row["mpi_encoding_seconds"] for row in rows)
    for expected, name, timings in (
        (serial_work, "sequential", serial), (parallel_work, "MPI", measured),
    ):
        if not isclose(expected, timings["sum_of_segment_encode_times"], abs_tol=1e-6):
            raise ValueError(f"Segment times do not add up to the {name} report's work total.")
    worker_work = sum(row["busy_seconds"] for row in workers)
    average_work = worker_work / count
    serial_bound = max(serial_work / count, max(row["sequential_encoding_seconds"] for row in rows))
    measured_bound = max(average_work, max(row["mpi_encoding_seconds"] for row in rows))
    source_stages = {key: serial[key] for key in SERIAL_STAGES if key in serial}
    mpi_stages = {key: measured[key] for key in SERIAL_STAGES if key in measured}
    analysis = {
        "schema_version": 1,
        "mode": "mpi_performance_diagnostic",
        "input_sha256": sequential["input_sha256"],
        "validation_mode": parallel.get("validation_mode", "strict"),
        "scheduler": mpi["policy"],
        "ffmpeg_threads": parallel["settings"]["threads"],
        "segment_count": len(rows),
        "worker_count": count,
        "active_worker_count": len(active),
        "encoding": {
            "sequential_wall_seconds": serial_wall,
            "mpi_makespan_seconds": makespan,
            "sequential_segment_work_seconds": serial_work,
            "mpi_segment_work_seconds": parallel_work,
            "mpi_worker_busy_seconds": worker_work,
            "mpi_worker_idle_seconds": sum(row["idle_seconds"] for row in workers),
            "work_inflation_ratio": parallel_work / serial_work,
            "segments_slower_than_sequential": sum(row["slowdown_ratio"] > 1 for row in rows),
            "speedup": speedup["encode_only"],
            "efficiency_percent": 100 * speedup["encode_only"] / count,
            "worker_utilization_percent": 100 * worker_work / (count * makespan),
            "mpi_seconds_for_80_percent_efficiency": serial_wall / (0.8 * count),
        },
        "imbalance": {
            "critical_worker_rank": critical["rank"],
            "critical_worker_finish_seconds": critical["last_finish_seconds"],
            "critical_worker_non_encoding_before_finish_seconds": (
                critical["last_finish_seconds"] - critical["busy_seconds"]
            ),
            "active_worker_finish_spread_seconds": (
                critical["last_finish_seconds"] - min(row["last_finish_seconds"] for row in active)
            ),
            "busiest_worker_rank": busiest["rank"],
            "busiest_worker_above_mean_work_seconds": busiest["busy_seconds"] - average_work,
            "makespan_above_mean_work_seconds": makespan - average_work,
        },
        "coordination": {
            "measured_mpi_dispatch_call_seconds": mpi.get("dispatch_call_seconds"),
            "last_worker_finish_to_encode_end_seconds": makespan - critical["last_finish_seconds"],
            "synchronization_overhead_seconds": None,
            "note": "Worker gaps and coordinator drain can include scheduling, logging and communication. "
                    "Dispatch calls may overlap worker execution.",
        },
        "work_bounds": {
            "definition": "max(total task time / workers, longest task) with each task time held fixed",
            "status": "theoretical",
            "sequential_cost_lower_bound_seconds": serial_bound,
            "observed_mpi_cost_lower_bound_seconds": measured_bound,
            "observed_mpi_cost_efficiency_ceiling_percent": 100 * serial_wall / (count * measured_bound),
            "note": "Concurrent task durations can change with placement and concurrency.",
        },
        "oracle_simulation": {
            "status": "non_deployable_theoretical",
            "inputs": "recorded sequential segment times with interchangeable workers and fixed costs",
            "fifo_makespan_seconds": simulate_list_makespan(
                [row["sequential_encoding_seconds"] for row in rows], count,
            ),
            "lpt_makespan_seconds": simulate_list_makespan(
                sorted((row["sequential_encoding_seconds"] for row in rows), reverse=True), count,
            ),
        },
        "pipeline": {
            "sequential_end_to_end_seconds": serial["baseline_end_to_end"],
            "mpi_end_to_end_seconds": measured["baseline_end_to_end"],
            "sequential_outside_encoding_seconds": serial["baseline_end_to_end"] - serial_wall,
            "mpi_outside_encoding_seconds": measured["baseline_end_to_end"] - makespan,
            "sequential_stages_seconds": source_stages,
            "mpi_stages_seconds": mpi_stages,
            "end_to_end_speedup": speedup["end_to_end"],
            "end_to_end_efficiency_percent": 100 * speedup["end_to_end"] / count,
        },
        "workers": workers,
    }
    return analysis, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequential", type=Path)
    parser.add_argument("mpi", type=Path)
    parser.add_argument("--logs", type=Path, help="directory containing the matching GNU time sweep logs")
    parser.add_argument("--output-dir", type=Path, required=True, help="new diagnostic report directory")
    args = parser.parse_args()
    try:
        serial, mpi = [json.loads(path.read_text(encoding="utf-8")) for path in (args.sequential, args.mpi)]
        analysis, rows = diagnose(serial, mpi)
        analysis["reports"] = {"sequential": str(args.sequential.resolve()), "mpi": str(args.mpi.resolve())}
        analysis["cpu_resources"] = {
            "scope": "GNU time whole-command accounting",
            "note": "CPU time and context switches are contention indicators. "
                    "They cannot isolate encoding-only contention, migration, thermal or memory effects.",
            "sequential": read_time_log(args.logs / f"{args.sequential.stem}.log", args.sequential) if args.logs else None,
            "mpi": read_time_log(args.logs / f"{args.mpi.stem}.log", args.mpi) if args.logs else None,
        }
        args.output_dir.mkdir(parents=True, exist_ok=False)
        with (args.output_dir / "summary.json").open("x", encoding="utf-8") as file:
            json.dump(analysis, file, indent=2, allow_nan=False)
            file.write("\n")
        with (args.output_dir / "segments.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        print(f"Diagnostic failed: {exc}", file=sys.stderr)
        return 1
    encoding = analysis["encoding"]
    bound = analysis["work_bounds"]["observed_mpi_cost_efficiency_ceiling_percent"]
    print(
        f"{len(rows)} segments | {encoding['efficiency_percent']:.2f}% encoding efficiency | "
        f"{encoding['work_inflation_ratio']:.3f}x worker-time inflation | "
        f"{bound:.2f}% fixed-cost efficiency ceiling"
    )
    print(f"Reports: {args.output_dir / 'summary.json'}, {args.output_dir / 'segments.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
