"""Run single-machine MPI transcoding with rank 0 as the coordinator."""

import argparse
import json
import math
import sys
from collections import deque
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from socket import gethostname
from time import perf_counter

from src.compression.configurations import CONFIGURATIONS
from src.core.segmenter import Segment
from src.core.transcoder import TranscodeError
from src.mpi.scheduling import AdaptiveCapacity, estimate_costs, longest_first
from src.mpi.worker import (
    FINISHED_TAG, PREPARED_TAG, RESULT_TAG, WORK_TAG, Assignment, DynamicWorker, WorkerResult,
    execute_assignment, rank_log, serve_dynamic, wait_for_coordinator,
)
from src.sequential_segmented import (
    EncodedSegment, prepare_report_paths, run_segmented_pipeline, write_segment_reports,
)

SCHEDULER_POLICIES = {
    "static": "static_contiguous",
    "block-cyclic": "block_cyclic",
    "dynamic": "dynamic",
    "guided": "guided",
    "lpt": "lpt",
    "adaptive": "adaptive",
}


def _ordered_segments(segments: list[Segment], worker_count: int) -> list[Segment]:
    if worker_count < 1:
        raise ValueError("At least one worker is required.")
    ordered = sorted(segments, key=lambda segment: segment.index)
    if [segment.index for segment in ordered] != list(range(len(ordered))):
        raise TranscodeError("Expected a complete, unique segment manifest.")
    return ordered


def static_blocks(segments: list[Segment], worker_count: int) -> list[list[Segment]]:
    """Assign balanced, contiguous blocks by segment count to ranks 1..N."""
    ordered = _ordered_segments(segments, worker_count)
    quotient, remainder = divmod(len(ordered), worker_count)
    blocks, offset = [], 0
    for index in range(worker_count):
        count = quotient + (index < remainder)
        blocks.append(ordered[offset:offset + count])
        offset += count
    return blocks


def block_cyclic(segments: list[Segment], worker_count: int) -> list[list[Segment]]:
    """Assign single-segment blocks round-robin before encoding starts."""
    ordered = _ordered_segments(segments, worker_count)
    return [ordered[offset::worker_count] for offset in range(worker_count)]


def collect_results(
    blocks: list[list[Segment]], replies: list[WorkerResult | None],
) -> list[EncodedSegment]:
    """Validate each rank's results and return them in chronological order."""
    if len(replies) != len(blocks):
        raise TranscodeError("MPI did not return one reply per worker.")
    completed = []
    for rank, (assigned, reply) in enumerate(zip(blocks, replies), 1):
        if not isinstance(reply, WorkerResult) or reply.rank != rank:
            raise TranscodeError(f"Missing or invalid reply from rank {rank}.")
        if reply.error is not None:
            raise TranscodeError(reply.error)
        if reply.hostname != gethostname():
            raise TranscodeError("Phase 5A requires all workers to run on the coordinator's machine.")
        expected = sorted(segment.index for segment in assigned)
        actual = sorted(row.segment.index for row in reply.completed)
        if actual != expected or any(row.worker_rank != rank for row in reply.completed):
            raise TranscodeError(f"Rank {rank} returned incorrect, missing, or duplicate segments.")
        completed.extend(reply.completed)
    return sorted(completed, key=lambda row: row.segment.index)


def guided_chunk_size(remaining_segments: int, worker_count: int) -> int:
    """Return the guided chunk size, using all configured workers as the divisor."""
    if remaining_segments < 0 or worker_count < 1:
        raise ValueError("Expected a nonnegative segment count and at least one worker.")
    return max(1, (remaining_segments + worker_count - 1) // worker_count)


def dispatch_dynamic(
    comm, ordered, worker_count, directory, settings, clock, receive, *,
    guided: bool = False, chunk_log: list[dict] | None = None,
    costs: dict[int, float] | None = None, adaptive: AdaptiveCapacity | None = None,
    prediction: dict | None = None,
):
    """Keep one chunk per rank in flight. A completed chunk requests the next."""
    pending = deque(ordered)
    active = {}
    running = {}
    idle = set()
    assignments = [[] for _ in range(worker_count)]
    replies = [WorkerResult(rank, None, gethostname(), []) for rank in range(1, worker_count + 1)]
    dispatch_seconds = 0.0
    failure = None

    def send_next(rank):
        nonlocal dispatch_seconds
        if failure is not None or not pending:
            comm.send(None, dest=rank, tag=WORK_TAG)
            return True
        remaining = len(pending)
        if adaptive is not None:
            decision_started = perf_counter()
            candidate = adaptive.choose(rank, pending, running, decision_started)
            prediction["decision_seconds"] += perf_counter() - decision_started
            if candidate is None:
                prediction["deferred_assignments"] += 1
                return False
            pending.remove(candidate)
            chunk = [candidate]
        else:
            count = guided_chunk_size(remaining, worker_count) if guided else 1
            chunk = [pending.popleft() for _ in range(count)]
        active[rank] = chunk
        assignments[rank - 1].extend(chunk)
        ids = [segment.index for segment in chunk]
        if guided:
            rank_log(0, f"Dispatched guided chunk {ids} to rank {rank}")
        else:
            rank_log(0, f"Dispatched segment {ids[0]} to rank {rank}")
        chunk_id = len(chunk_log) if chunk_log is not None else None
        sent = perf_counter()
        if adaptive is not None:
            running[rank] = (ids[0], sent)
        comm.send(Assignment(chunk, directory, settings, clock, sent, chunk_id), dest=rank, tag=WORK_TAG)
        dispatch_seconds += perf_counter() - sent
        if chunk_log is not None:
            chunk_log.append({
                "chunk_id": chunk_id, "worker_rank": rank, "segment_ids": ids,
                "remaining_before_dispatch": remaining,
                "dispatched_after_dispatch_seconds": sent - clock,
            })
            if costs is not None:
                chunk_log[-1]["estimated_task_cost"] = costs[ids[0]]
            if adaptive is not None:
                chunk_log[-1]["estimated_worker_rate"] = adaptive.rate(rank)
                chunk_log[-1]["estimated_encoding_seconds"] = costs[ids[0]] / adaptive.rate(rank)
        return True

    def refill_idle():
        for rank in sorted(idle, key=lambda peer: (-adaptive.rate(peer), peer)):
            if send_next(rank):
                idle.remove(rank)

    if adaptive is None:
        for rank in range(1, worker_count + 1):
            send_next(rank)
    else:
        idle.update(range(1, worker_count + 1))
        refill_idle()
    while active:
        rank, reply = receive()
        chunk = active.pop(rank)
        running.pop(rank, None)
        try:
            if not isinstance(reply, WorkerResult) or reply.rank != rank:
                raise TranscodeError(f"Missing or invalid reply from rank {rank}.")
            if reply.error is not None:
                raise TranscodeError(reply.error)
            expected = [segment.index for segment in chunk]
            actual = [result.segment.index for result in reply.completed]
            if (reply.hostname != gethostname() or actual != expected
                    or any(result.worker_rank != rank for result in reply.completed)):
                raise TranscodeError(f"Rank {rank} returned an unexpected result for chunk {expected}.")
            completed = replies[rank - 1].completed + reply.completed
            replies[rank - 1] = WorkerResult(rank, reply.pid, reply.hostname, completed)
            if adaptive is not None:
                result = reply.completed[0]
                adaptive.observe(rank, result.segment.index, result.seconds)
        except TranscodeError as exc:
            if failure is None:
                failure = exc
        if adaptive is None:
            send_next(rank)
        else:
            idle.add(rank)
            refill_idle()
    if failure is not None:
        raise failure
    return assignments, replies, dispatch_seconds


def _concurrent_encoding(rows: list[dict]) -> bool:
    return any(
        first["worker_rank"] != second["worker_rank"]
        and first["started_after_dispatch_seconds"] < second["finished_after_dispatch_seconds"]
        and second["started_after_dispatch_seconds"] < first["finished_after_dispatch_seconds"]
        for first, second in combinations(rows, 2)
    )


def compare_speedup(sequential: dict, parallel: dict) -> dict:
    """Calculate speedup only for a verified, equivalent sequential workload."""
    if sequential.get("mode") != "sequential_segmented" or not sequential.get("input_sha256"):
        return {"status": "unavailable", "reason": "Use a fresh sequential segmented report with a source SHA-256."}
    if sequential.get("validation_mode", "strict") != parallel.get("validation_mode", "strict"):
        return {"status": "unavailable", "reason": "The validation modes differ."}
    if sequential.get("segmentation_cache") != parallel.get("segmentation_cache"):
        return {"status": "unavailable", "reason": "The segmentation cache states differ."}
    for key in ("input_sha256", "ffmpeg_version", "settings", "target_segment_seconds",
                "segment_count", "timing_scope", "validation"):
        if sequential.get(key) != parallel.get(key):
            return {"status": "unavailable", "reason": f"The reports differ in {key}."}
    if (sequential.get("quality") is None) != (parallel.get("quality") is None):
        return {"status": "unavailable", "reason": "Run both pipelines with the same quality option."}

    def manifest(report: dict) -> list[tuple]:
        return [
            (row["segment_index"], row["source_duration_exact"], row["source_size_bytes"])
            for row in report["segments"]
        ]

    results = {"status": "available"}
    try:
        if manifest(sequential) != manifest(parallel):
            return {"status": "unavailable", "reason": "The segment manifests differ."}
        for label, key in (("encode_only", "encode_segments"), ("end_to_end", "baseline_end_to_end")):
            serial_seconds = sequential["timings_seconds"][key]
            parallel_seconds = parallel["timings_seconds"][key]
            if not all(math.isfinite(value) and value > 0 for value in (serial_seconds, parallel_seconds)):
                raise ValueError("Missing or invalid elapsed time.")
            results[label] = serial_seconds / parallel_seconds
    except (KeyError, TypeError, ValueError):
        return {"status": "unavailable", "reason": "A report lacks valid manifest or timing data."}
    return results


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--segment-seconds", default=60, type=int)
    parser.add_argument("--threads", default=CONFIGURATIONS["B"].threads, type=int,
                        help="FFmpeg thread setting per worker (default: %(default)s)")
    parser.add_argument("--report", type=Path, help="JSON report path; defaults to the output stem")
    parser.add_argument("--sequential-report", type=Path, help="equivalent sequential run for speedup")
    parser.add_argument("--quality", action="store_true", help="measure PSNR and SSIM separately")
    parser.add_argument("--validation", choices=("strict", "fast"), default="strict")
    parser.add_argument("--segment-cache", type=Path, help="opt-in directory for packet-copy segments")
    parser.add_argument("--scheduler", choices=SCHEDULER_POLICIES, default="static")
    args = parser.parse_args(argv)
    if args.segment_seconds < 1:
        parser.error("Target segment duration must be positive.")
    if args.threads < 1:
        parser.error("FFmpeg thread setting must be positive.")
    return args


def _run_coordinator(comm, argv: list[str] | None, mpi_library: str) -> int:
    size = comm.Get_size()
    dispatched = False
    worker_summary = []
    chunk_log = []
    prediction = {}
    dispatch_time = 0.0

    def signal_workers(tag: int) -> None:
        for rank in range(1, size):
            comm.send(None, dest=rank, tag=tag)

    def encode_parallel(segments, directory, settings):
        nonlocal dispatched, dispatch_time
        count = size - 1
        clock = perf_counter()
        if args.scheduler in ("dynamic", "guided", "lpt", "adaptive"):
            from mpi4py import MPI

            ordered = _ordered_segments(segments, count)
            costs, adaptive = None, None
            if args.scheduler in ("lpt", "adaptive"):
                prediction_started = perf_counter()
                costs = estimate_costs(ordered)
                ordered = longest_first(ordered, costs)
                if args.scheduler == "adaptive":
                    adaptive = AdaptiveCapacity(costs)
                prediction.update(
                    model="mean_of_source_duration_and_byte_rate_normalized_size",
                    setup_seconds=perf_counter() - prediction_started,
                    decision_seconds=0.0,
                )
                if adaptive is not None:
                    prediction["deferred_assignments"] = 0

            def receive():
                status = MPI.Status()
                reply = comm.recv(source=MPI.ANY_SOURCE, tag=RESULT_TAG, status=status)
                return status.Get_source(), reply

            bootstrap_started = perf_counter()
            dispatched = True
            signal_workers(PREPARED_TAG)
            comm.scatter([None, *(DynamicWorker() for _ in range(count))], root=0)
            bootstrap_time = perf_counter() - (clock if costs is None else bootstrap_started)
            blocks, replies, send_time = dispatch_dynamic(
                comm, ordered, count, directory, settings, clock, receive,
                guided=args.scheduler == "guided", chunk_log=chunk_log,
                costs=costs, adaptive=adaptive, prediction=prediction,
            )
            dispatch_time = bootstrap_time + send_time
            if adaptive is not None:
                prediction["observed_worker_capacities"] = [
                    {"rank": rank, "estimated_rate": adaptive.rate(rank), "completed_samples": samples}
                    for rank, (_, samples) in sorted(adaptive.observations.items())
                ]
        else:
            distribute = block_cyclic if args.scheduler == "block-cyclic" else static_blocks
            blocks = distribute(segments, count)
            for rank, block in enumerate(blocks, 1):
                rank_log(0, f"Assigned {[segment.index for segment in block]} to rank {rank}")
            sent = perf_counter()
            assignments = [None, *(Assignment(block, directory, settings, clock, sent) for block in blocks)]
            dispatched = True
            signal_workers(PREPARED_TAG)
            comm.scatter(assignments, root=0)
            dispatch_time = perf_counter() - sent
            rank_log(0, "Collecting worker results")
            replies = comm.gather(None, root=0)[1:]
        completed = collect_results(blocks, replies)
        for rank, (block, reply) in enumerate(zip(blocks, replies), 1):
            worker_summary.append({
                "rank": rank,
                "pid": reply.pid,
                "hostname": reply.hostname,
                "assigned_segments": [segment.index for segment in block],
                "completed_segments": sorted(result.segment.index for result in reply.completed),
                "encoding_seconds": sum(result.seconds for result in reply.completed),
            })
        return completed

    status = 1
    try:
        args = _parse_args(argv)
        if size < 2:
            raise TranscodeError("Launch with at least two MPI ranks (one coordinator and one worker).")
        json_path, csv_path = prepare_report_paths(args.output, args.report)
        sequential = None
        if args.sequential_report is not None:
            with args.sequential_report.expanduser().open(encoding="utf-8") as file:
                sequential = json.load(file)
            if not isinstance(sequential, dict):
                raise ValueError("The sequential report must contain a JSON object.")

        report = run_segmented_pipeline(
            args.input, args.output, args.segment_seconds, encode_tasks=encode_parallel,
            quality=args.quality, validation_mode=args.validation, cache_dir=args.segment_cache,
            settings=replace(CONFIGURATIONS["B"], threads=args.threads),
            log=lambda message: rank_log(0, message),
        )
        report["mode"] = "mpi_segmented"
        timings = report["timings_seconds"]
        makespan = timings["encode_segments"]
        for worker in worker_summary:
            busy = worker["encoding_seconds"]
            worker.update({
                "busy_seconds": busy, "idle_seconds": max(0.0, makespan - busy),
                "utilization": busy / makespan if makespan > 0 else None,
            })
        report["mpi"] = {
            "library": mpi_library, "policy": SCHEDULER_POLICIES[args.scheduler],
            "total_ranks": size, "worker_count": size - 1,
            "parallel_encoding_wall_seconds": makespan,
            "encoding_makespan_seconds": makespan, "dispatch_call_seconds": dispatch_time,
            "concurrent_encoding_observed": _concurrent_encoding(report["segments"]),
            "workers": worker_summary,
        }
        if chunk_log:
            report["mpi"]["assigned_chunks"] = chunk_log
        if prediction:
            report["mpi"]["scheduling_prediction"] = prediction
        report["speedup"] = (
            compare_speedup(sequential, report) if sequential is not None
            else {"status": "unavailable", "reason": "No sequential report supplied."}
        )
        if report["speedup"]["status"] == "available":
            for scope in ("encode_only", "end_to_end"):
                report["speedup"][f"{scope}_efficiency"] = report["speedup"][scope] / (size - 1)
        write_segment_reports(report, json_path, csv_path)
        print(
            f"Parallel encoding wall time: {timings['encode_segments']:.3f} s\n"
            f"Validated end-to-end: {timings['baseline_end_to_end']:.3f} s\n"
            f"Concurrent worker encoding observed: {report['mpi']['concurrent_encoding_observed']}\n"
            f"Video: {report['output']['input_path']}\nJSON: {json_path}\nCSV: {csv_path}",
            flush=True,
        )
        speedup = report["speedup"]
        if speedup["status"] == "available":
            print(f"Encode-only speedup: {speedup['encode_only']:.3f}x", flush=True)
            print(f"End-to-end speedup: {speedup['end_to_end']:.3f}x", flush=True)
        else:
            print(f"Speedup unavailable: {speedup['reason']}", flush=True)
        status = 0
    except SystemExit as exc:
        status = int(exc.code)
    except KeyboardInterrupt:
        print("[Rank 0] Interrupted by the user.", file=sys.stderr, flush=True)
        status = 130
    except Exception as exc:
        print(f"[Rank 0] Error: {exc}", file=sys.stderr, flush=True)
    finally:
        if not dispatched and size > 1:
            # A preparation failure or --help must release workers waiting for work.
            signal_workers(PREPARED_TAG)
            comm.scatter([None] * size, root=0)
        if size > 1:
            signal_workers(FINISHED_TAG)
            comm.bcast(status, root=0)
    return status


def run_mpi(comm, argv: list[str] | None = None, mpi_library: str = "unknown") -> int:
    rank = comm.Get_rank()
    if rank == 0:
        return _run_coordinator(comm, argv, mpi_library)
    wait_for_coordinator(comm, PREPARED_TAG)
    assignment = comm.scatter(None, root=0)
    if isinstance(assignment, DynamicWorker):
        serve_dynamic(comm, rank)
    elif assignment is not None:
        reply = execute_assignment(rank, assignment)
        comm.gather(reply, root=0)
    wait_for_coordinator(comm, FINISHED_TAG)
    return comm.bcast(None, root=0)


def main() -> int:
    try:
        from mpi4py import MPI
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"MPI unavailable: {exc}. Load Open MPI and install mpi4py in this Python.", file=sys.stderr)
        return 1
    return run_mpi(MPI.COMM_WORLD, mpi_library=MPI.Get_library_version().strip())


if __name__ == "__main__":
    raise SystemExit(main())
