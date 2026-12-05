"""Encode tasks in an MPI worker and return errors as results."""

from dataclasses import dataclass
from os import getpid
from pathlib import Path
from socket import gethostname
from time import perf_counter, sleep

from src.compression.configurations import CompressionConfig
from src.core.segmenter import Segment
from src.sequential_segmented import EncodedSegment, encode_segment

WORK_TAG = 1
RESULT_TAG = 2
PREPARED_TAG = 3
FINISHED_TAG = 4


@dataclass(frozen=True)
class Assignment:
    segments: list[Segment]
    directory: Path
    settings: CompressionConfig
    dispatch_clock: float
    sent_clock: float | None = None
    chunk_id: int | None = None


@dataclass(frozen=True)
class DynamicWorker:
    """Switch this rank from one static batch to the shared queue loop."""


@dataclass(frozen=True)
class WorkerResult:
    rank: int
    pid: int | None
    hostname: str
    completed: list[EncodedSegment]
    error: str | None = None


def rank_log(rank: int, message: str) -> None:
    print(f"[Rank {rank}] {message}", flush=True)


def execute_assignment(rank: int, assignment: Assignment) -> WorkerResult:
    """Process a chunk sequentially and return errors to the coordinator."""
    completed = []
    pid, hostname = getpid(), gethostname()
    if not assignment.segments:
        rank_log(rank, f"No segments assigned (PID {pid})")

    for segment in assignment.segments:
        try:
            rank_log(rank, f"Encoding segment {segment.index} (PID {pid})")
            start = perf_counter()
            encoded = encode_segment(segment, assignment.directory, assignment.settings)
            finish = perf_counter()
            completed.append(EncodedSegment(
                encoded, finish - start, rank,
                start - assignment.dispatch_clock, finish - assignment.dispatch_clock,
                (assignment.sent_clock - assignment.dispatch_clock
                 if assignment.sent_clock is not None else None),
                assignment.chunk_id,
            ))
            rank_log(rank, f"Completed segment {segment.index} in {finish - start:.3f} s")
        except Exception as exc:
            error = f"Rank {rank}, segment {segment.index}: {type(exc).__name__}: {exc}"
            rank_log(rank, error)
            return WorkerResult(rank, pid, hostname, completed, error)
    return WorkerResult(rank, pid, hostname, completed)


def serve_dynamic(comm, rank: int) -> None:
    while (assignment := comm.recv(source=0, tag=WORK_TAG)) is not None:
        comm.send(execute_assignment(rank, assignment), dest=0, tag=RESULT_TAG)


def wait_for_coordinator(comm, tag: int) -> None:
    """Sleep between MPI probes while rank 0 is doing long serial stages."""
    while not comm.Iprobe(source=0, tag=tag):
        sleep(0.01)
    comm.recv(source=0, tag=tag)
