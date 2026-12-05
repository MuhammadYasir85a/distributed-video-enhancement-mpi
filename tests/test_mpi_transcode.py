"""Unit and optional local Open MPI integration tests for Phase 5A."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from socket import gethostname
from unittest.mock import Mock

import pytest

from src.compression.configurations import CONFIGURATIONS
from src.core.segmenter import Segment
from src.core.transcoder import TranscodeError
from src.mpi import worker
from src.mpi.scheduling import AdaptiveCapacity, estimate_costs, longest_first
from src.mpi_transcode import (
    _concurrent_encoding, block_cyclic, collect_results, compare_speedup, dispatch_dynamic, guided_chunk_size,
    run_mpi, static_blocks,
)
from src.sequential_segmented import EncodedSegment
from tests.test_sequential_segmented import clip


def _segments(n: int) -> list[Segment]:
    return [Segment(index, Path(f"segment-{index:06d}.mp4"), Fraction(1)) for index in range(n)]


def test_static_blocks_cover_every_segment_once():
    blocks = static_blocks(list(reversed(_segments(10))), 3)
    assert [[segment.index for segment in block] for block in blocks] == [
        [0, 1, 2, 3], [4, 5, 6], [7, 8, 9],
    ]
    assert [len(block) for block in static_blocks(_segments(2), 4)] == [1, 1, 0, 0]


def test_static_assignment_rejects_duplicates():
    first, _ = _segments(2)
    with pytest.raises(TranscodeError, match="unique segment manifest"):
        static_blocks([first, first], 2)


def test_worker_uses_same_encoder_and_reports_later_failure(tmp_path, monkeypatch):
    segments = _segments(3)
    output = replace(segments[0], path=tmp_path / segments[0].path.name)
    encode = Mock(side_effect=[output, TranscodeError("FFmpeg error")])
    monkeypatch.setattr(worker, "encode_segment", encode)
    monkeypatch.setattr(worker, "perf_counter", Mock(side_effect=[10, 12, 13]))
    assignment = worker.Assignment(segments, tmp_path, CONFIGURATIONS["B"], 8)

    reply = worker.execute_assignment(2, assignment)

    assert reply.rank == 2
    assert reply.error == "Rank 2, segment 1: TranscodeError: FFmpeg error"
    assert reply.completed == [EncodedSegment(output, 2, 2, 2, 4)]
    assert encode.call_count == 2
    encode.assert_called_with(segments[1], tmp_path, CONFIGURATIONS["B"])
    with pytest.raises(TranscodeError, match="Rank 2, segment 1"):
        collect_results([[segments[2]], segments], [
            worker.WorkerResult(1, 10, gethostname(), [EncodedSegment(segments[2], 1, 1)]),
            reply,
        ])


def test_collect_sorts_by_segment_index_and_rejects_bad_results():
    segments = _segments(3)
    blocks = static_blocks(segments, 2)
    first = worker.WorkerResult(1, 100, gethostname(), [
        EncodedSegment(segments[1], 1, 1), EncodedSegment(segments[0], 2, 1),
    ])
    second = worker.WorkerResult(2, 200, gethostname(), [EncodedSegment(segments[2], 1, 2)])
    assert [row.segment.index for row in collect_results(blocks, [first, second])] == [0, 1, 2]
    with pytest.raises(TranscodeError, match="duplicate segments"):
        collect_results(blocks, [replace(first, completed=[first.completed[0]] * 2), second])


def test_coordinator_releases_workers_when_preparation_fails(tmp_path):
    comm = Mock()
    comm.Get_rank.return_value = 0
    comm.Get_size.return_value = 3
    status = run_mpi(comm, [str(tmp_path / "missing.mp4"), str(tmp_path / "out.mp4")])
    assert status == 1
    comm.scatter.assert_called_once_with([None, None, None], root=0)
    comm.gather.assert_not_called()
    comm.bcast.assert_called_once_with(1, root=0)


def test_worker_collective_protocol_returns_coordinator_status(monkeypatch, tmp_path):
    comm = Mock()
    comm.Get_rank.return_value = 1
    assignment = worker.Assignment(_segments(1), tmp_path, CONFIGURATIONS["B"], 0)
    comm.scatter.return_value = assignment
    comm.bcast.return_value = 1
    reply = worker.WorkerResult(1, 100, gethostname(), [], "FFmpeg failed")
    run_assignment = Mock(return_value=reply)
    monkeypatch.setattr("src.mpi_transcode.execute_assignment", run_assignment)
    assert run_mpi(comm) == 1
    run_assignment.assert_called_once_with(1, assignment)
    comm.gather.assert_called_once_with(reply, root=0)

    comm.reset_mock()
    comm.scatter.return_value = None
    assert run_mpi(comm) == 1
    comm.gather.assert_not_called()


def test_worker_failure_ends_coordinator_run_without_report(tmp_path, monkeypatch, capsys):
    comm = Mock()
    comm.Get_rank.return_value = 0
    comm.Get_size.return_value = 2
    comm.gather.return_value = [None, worker.WorkerResult(1, 100, gethostname(), [], "Rank 1 failed")]

    def pipeline(_source, _output, _target, *, encode_tasks, **_kwargs):
        return encode_tasks(_segments(1), tmp_path, CONFIGURATIONS["B"])

    monkeypatch.setattr("src.mpi_transcode.run_segmented_pipeline", pipeline)
    assert run_mpi(comm, ["input.mp4", str(tmp_path / "out.mp4")]) == 1
    assert "Rank 1 failed" in capsys.readouterr().err
    assert comm.scatter.call_count == 1
    comm.gather.assert_called_once_with(None, root=0)
    comm.bcast.assert_called_once_with(1, root=0)
    assert not (tmp_path / "out.json").exists()


def test_only_cross_rank_overlapping_intervals_show_concurrency():
    first = {"worker_rank": 1, "started_after_dispatch_seconds": 0, "finished_after_dispatch_seconds": 2}
    second = {"worker_rank": 2, "started_after_dispatch_seconds": 1, "finished_after_dispatch_seconds": 3}
    assert _concurrent_encoding([first, second])
    assert not _concurrent_encoding([first, {**second, "worker_rank": 1}])
    assert not _concurrent_encoding([first, {**second, "started_after_dispatch_seconds": 2}])


def test_speedup_uses_encode_wall_and_end_to_end_times_for_same_workload():
    serial = {
        "mode": "sequential_segmented",
        "input_sha256": "identical input",
        "settings": {"threads": 2},
        "target_segment_seconds": 60,
        "segments": [{"segment_index": 0, "source_duration_exact": "1", "source_size_bytes": 10}],
        "timings_seconds": {"encode_segments": 80, "baseline_end_to_end": 160},
    }
    parallel = {**serial, "mode": "mpi_segmented", "timings_seconds": {
        "encode_segments": 40, "baseline_end_to_end": 100, "sum_of_segment_encode_times": 75,
    }}
    assert compare_speedup(serial, parallel) == {
        "status": "available", "encode_only": 2, "end_to_end": 1.6,
    }
    assert compare_speedup(serial, {**parallel, "input_sha256": "other"})["status"] == "unavailable"
    assert compare_speedup(serial, {**parallel, "segments": []})["status"] == "unavailable"


def test_block_cyclic_assigns_round_robin():
    assert [[item.index for item in block] for block in block_cyclic(_segments(6), 2)] == [
        [0, 2, 4], [1, 3, 5],
    ]


def _dynamic_reply(rank, segment):
    return rank, worker.WorkerResult(rank, 10 + rank, gethostname(), [EncodedSegment(segment, 1, rank)])


def test_dynamic_dispatch_uses_first_available_worker(tmp_path):
    segments = _segments(4)
    comm = Mock()
    events = iter([_dynamic_reply(2, segments[1]), _dynamic_reply(2, segments[2]),
                   _dynamic_reply(1, segments[0]), _dynamic_reply(2, segments[3])])
    blocks, replies, _ = dispatch_dynamic(
        comm, segments, 2, tmp_path, CONFIGURATIONS["B"], 0, lambda: next(events),
    )
    assert [[item.index for item in block] for block in blocks] == [[0], [1, 2, 3]]
    assert [row.segment.index for row in collect_results(blocks, replies)] == list(range(4))
    assert sorted(call.kwargs["dest"] for call in comm.send.call_args_list if call.args == (None,)) == [1, 2]


@pytest.mark.parametrize("adaptive", [False, True])
def test_dynamic_failure_drains_active_work_and_stops_workers(tmp_path, adaptive):
    segments = _segments(3)
    comm = Mock()
    events = iter([(2, worker.WorkerResult(2, 12, gethostname(), [], "encode failure")),
                   _dynamic_reply(1, segments[0])])
    costs = dict.fromkeys(range(3), 1.0) if adaptive else None
    with pytest.raises(TranscodeError, match="encode failure"):
        dispatch_dynamic(
            comm, segments, 2, tmp_path, CONFIGURATIONS["B"], 0, lambda: next(events),
            costs=costs, adaptive=AdaptiveCapacity(costs) if adaptive else None,
            prediction={"decision_seconds": 0.0, "deferred_assignments": 0},
        )
    sends = comm.send.call_args_list
    assert [call.args[0].segments[0].index for call in sends if call.args[0] is not None] == [0, 1]
    assert [call.kwargs["dest"] for call in sends if call.args == (None,)] == [2, 1]


@pytest.mark.parametrize("guided", [False, True], ids=["dynamic", "guided"])
def test_queue_workers_without_segments_receive_stop(tmp_path, guided):
    segments = _segments(1)
    comm = Mock()
    blocks, replies, _ = dispatch_dynamic(
        comm, segments, 3, tmp_path, CONFIGURATIONS["B"], 0,
        lambda: _dynamic_reply(1, segments[0]), guided=guided,
    )
    assert [len(block) for block in blocks] == [1, 0, 0]
    assert len(collect_results(blocks, replies)) == 1
    assert [call.kwargs["dest"] for call in comm.send.call_args_list if call.args == (None,)] == [2, 3, 1]


@pytest.mark.parametrize("remaining,workers,expected", [(20, 6, 4), (7, 3, 3), (6, 3, 2), (2, 8, 1), (0, 4, 1)])
def test_guided_chunk_size(remaining, workers, expected):
    assert guided_chunk_size(remaining, workers) == expected


def _chunk_reply(rank, segments):
    return rank, worker.WorkerResult(
        rank, 10 + rank, gethostname(), [EncodedSegment(segment, 1, rank) for segment in segments],
    )


def test_guided_recalculates_ordered_chunks_and_refills_available_ranks(tmp_path):
    segments = _segments(10)
    comm, chunks = Mock(), []
    events = iter([
        _chunk_reply(3, segments[6:8]), _chunk_reply(2, segments[4:6]),
        _chunk_reply(2, segments[9:]), _chunk_reply(1, segments[:4]),
        _chunk_reply(3, segments[8:9]),
    ])
    blocks, replies, _ = dispatch_dynamic(
        comm, segments, 3, tmp_path, CONFIGURATIONS["B"], 0, lambda: next(events),
        guided=True, chunk_log=chunks,
    )
    assert [chunk["segment_ids"] for chunk in chunks] == [[0, 1, 2, 3], [4, 5], [6, 7], [8], [9]]
    assert [chunk["remaining_before_dispatch"] for chunk in chunks] == [10, 6, 4, 2, 1]
    assert [chunk["worker_rank"] for chunk in chunks] == [1, 2, 3, 3, 2]
    assert [row.segment.index for row in collect_results(blocks, replies)] == list(range(10))
    calls = comm.send.call_args_list
    assert [call.args[0].chunk_id for call in calls if call.args[0] is not None] == list(range(5))
    assert sorted(call.kwargs["dest"] for call in calls if call.args == (None,)) == [1, 2, 3]


@pytest.mark.parametrize("failure", ["error", "duplicate", "missing"])
def test_guided_failure_drains_other_chunks_without_dispatching_more(tmp_path, failure):
    segments = _segments(6)
    if failure == "error":
        partial = worker.WorkerResult(
            1, 11, gethostname(), [EncodedSegment(segments[0], 1, 1)], "encode failure",
        )
    else:
        returned = segments[:2] if failure == "missing" else [segments[0], segments[0], segments[2]]
        _, partial = _chunk_reply(1, returned)
    events = iter([(1, partial), _chunk_reply(2, segments[3:5])])
    comm = Mock()
    with pytest.raises(TranscodeError, match="encode failure|unexpected result for chunk"):
        dispatch_dynamic(
            comm, segments, 2, tmp_path, CONFIGURATIONS["B"], 0, lambda: next(events), guided=True,
        )
    calls = comm.send.call_args_list
    assert [[segment.index for segment in call.args[0].segments]
            for call in calls if call.args[0] is not None] == [[0, 1, 2], [3, 4]]
    assert [call.kwargs["dest"] for call in calls if call.args == (None,)] == [1, 2]


def test_lpt_predicts_and_orders_using_only_source_segments(tmp_path):
    segments = []
    for segment, size in zip(_segments(3), (10, 30, 30)):
        path = tmp_path / segment.path.name
        path.write_bytes(b"x" * size)
        segments.append(replace(segment, path=path))
    costs = estimate_costs(segments)
    assert costs[1] == costs[2] > costs[0]
    assert [segment.index for segment in longest_first(list(reversed(segments)), costs)] == [1, 2, 0]


def test_adaptive_normalizes_history_and_defers_work_with_better_predicted_finish():
    segments = _segments(3)
    model = AdaptiveCapacity({0: 60.0, 1: 10.0, 2: 60.0})
    assert model.rate(3) == 1
    model.observe(1, 0, 60)
    model.observe(2, 1, 10)
    assert model.rate(1) == model.rate(2) == model.rate(3) == 1

    for _ in range(5):
        model.observe(1, 0, 20)
        model.observe(2, 0, 5)
    running = {2: (0, 0.0)}
    assert model.rate(1) < model.rate(3) < model.rate(2)
    assert model.choose(1, [segments[2], segments[1]], running, 0.0) == segments[1]
    assert model.choose(1, [segments[2]], running, 0.0) is None
    assert model.choose(1, [segments[2]], {}, 0.0) == segments[2]


def test_adaptive_deferred_rank_is_reconsidered_and_terminated(tmp_path):
    segments = _segments(3)
    costs = dict.fromkeys(range(3), 60.0)
    model = AdaptiveCapacity(costs)
    for _ in range(5):
        model.observe(1, 0, 20)
        model.observe(2, 0, 5)
    prediction = {"decision_seconds": 0.0, "deferred_assignments": 0}
    events = iter(
        (2, worker.WorkerResult(2, 12, gethostname(), [EncodedSegment(segment, 5, 2)]))
        for segment in segments
    )
    comm = Mock()
    blocks, replies, _ = dispatch_dynamic(
        comm, segments, 2, tmp_path, CONFIGURATIONS["B"], 0, lambda: next(events),
        costs=costs, adaptive=model, prediction=prediction,
    )
    assert blocks == [[], segments]
    assert [row.segment for row in collect_results(blocks, replies)] == segments
    assert prediction["deferred_assignments"] == 2
    assert sorted(call.kwargs["dest"] for call in comm.send.call_args_list if call.args == (None,)) == [1, 2]


@pytest.mark.parametrize("scheduler", ["static", "block-cyclic", "dynamic", "guided", "lpt", "adaptive"])
def test_real_mpi_encodes_on_two_workers_and_validates_output(tmp_path, clip, scheduler):
    if not shutil.which("mpirun") or importlib.util.find_spec("mpi4py") is None:
        pytest.skip("Load Open MPI and install mpi4py to run the MPI integration test.")
    if os.geteuid() == 0:
        pytest.skip("Run this local Open MPI test as a regular user.")

    output = tmp_path / "mpi-result.mp4"
    report_path = tmp_path / "mpi-result.json"
    result = subprocess.run([
        "mpirun", "--bind-to", "none", "-np", "3", sys.executable, "-m", "src.mpi_transcode",
        str(clip), str(output), "--segment-seconds", "1", "--report", str(report_path),
        "--scheduler", scheduler, *(["--threads", "1"] if scheduler == "dynamic" else []),
    ], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[Rank 1] Encoding segment" in result.stdout
    assert "[Rank 2] Encoding segment" in result.stdout
    assert "[Rank 0] Validation PASSED" in result.stdout

    report = json.loads(report_path.read_text())
    assert report["settings"]["threads"] == (1 if scheduler == "dynamic" else 2)
    assert report["mpi"]["total_ranks"] == 3
    assert report["mpi"]["worker_count"] == 2
    assert len({item["pid"] for item in report["mpi"]["workers"]}) == 2
    assert [item["segment_index"] for item in report["segments"]] == [0, 1, 2, 3]
    if scheduler in ("static", "block-cyclic"):
        assert [item["worker_rank"] for item in report["segments"]] == (
            [1, 1, 2, 2] if scheduler == "static" else [1, 2, 1, 2]
        )
    assert all(
        item["dispatched_after_dispatch_seconds"] <= item["started_after_dispatch_seconds"]
        <= item["finished_after_dispatch_seconds"] for item in report["segments"]
    )
    assert report["mpi"]["parallel_encoding_wall_seconds"] == report["timings_seconds"]["encode_segments"]
    assert report["timings_seconds"]["baseline_end_to_end"] > report["timings_seconds"]["encode_segments"] > 0
    assert report["validation"]["validated_video_frames"] == 120
    assert report["validation"]["full_output_decode"] == "passed"
    assert report["validation"]["source_audio_packets_and_timestamps"] == "passed"
    assert report["output"]["audio_stream_count"] == 2
    if scheduler == "guided":
        assert report["mpi"]["policy"] == "guided"
        chunks = report["mpi"]["assigned_chunks"]
        assert [chunk["segment_ids"] for chunk in chunks] == [[0, 1], [2], [3]]
        assert [chunk["remaining_before_dispatch"] for chunk in chunks] == [4, 2, 1]
        assert [row["chunk_id"] for row in report["segments"]] == [0, 0, 1, 2]
        first, second = report["segments"][:2]
        assert first["worker_rank"] == second["worker_rank"] == chunks[0]["worker_rank"]
        assert first["finished_after_dispatch_seconds"] <= second["started_after_dispatch_seconds"]
        assert all(item["idle_seconds"] >= 0 for item in report["mpi"]["workers"])
        assert report["mpi"]["dispatch_call_seconds"] >= 0
    if scheduler in ("lpt", "adaptive"):
        metadata = report["mpi"]["scheduling_prediction"]
        chunks = report["mpi"]["assigned_chunks"]
        assert report["mpi"]["policy"] == scheduler
        assert metadata["setup_seconds"] > 0
        assert sorted(chunk["segment_ids"][0] for chunk in chunks) == [0, 1, 2, 3]
        estimates = [chunk["estimated_task_cost"] for chunk in chunks]
        if scheduler == "lpt":
            assert estimates == sorted(estimates, reverse=True)
        else:
            assert metadata["decision_seconds"] > 0
            assert sum(row["completed_samples"] for row in metadata["observed_worker_capacities"]) == 4
            assert all(chunk["estimated_encoding_seconds"] > 0 for chunk in chunks)
    assert report_path.with_suffix(".segments.csv").is_file()
    assert output.is_file()
