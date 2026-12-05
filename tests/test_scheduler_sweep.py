import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts import run_scheduler_sweep as sweep


def _report(seconds, threads, workers=0):
    report = {
        "mode": "mpi_segmented" if workers else "sequential_segmented",
        "input_sha256": "sample",
        "settings": {"threads": threads},
        "target_segment_seconds": seconds,
        "segment_count": 1,
        "segments": [{"segment_index": 0, "source_duration_exact": "4", "source_size_bytes": 120}],
        "validation_mode": "fast",
        "timings_seconds": {
            "encode_segments": 10 if workers else 35,
            "baseline_end_to_end": 20 if workers else 45,
        },
    }
    if workers:
        report["mpi"] = {
            "policy": "dynamic", "worker_count": workers, "total_ranks": workers + 1,
            "workers": [{"assigned_segments": [0], "busy_seconds": 9, "idle_seconds": 1}]
            + [{"assigned_segments": [], "busy_seconds": 0, "idle_seconds": 10}]
            * (workers - 1),
        }
    return report


def test_sweep_matches_each_mpi_run_to_its_own_control(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep, "inspect_video", lambda _: SimpleNamespace(duration_seconds=30))
    monkeypatch.setattr(sweep.shutil, "which", lambda _: "/usr/bin/mpirun")
    monkeypatch.setattr(sweep.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", [
        "run_scheduler_sweep", str(tmp_path / "sample.mkv"), "--label", "test",
        "--segment-seconds", "2", "5", "--threads", "1", "2", "--workers", "4",
        "--schedulers", "dynamic",
    ])

    def fake_run(command, log_path):
        def option(flag):
            return command[command.index(flag) + 1]

        path = Path(option("--report"))
        seconds = int(option("--segment-seconds"))
        threads = int(option("--threads"))
        workers = 0
        if "--sequential-report" in command:
            baseline = Path(option("--sequential-report"))
            assert baseline == path.with_name("sequential.json")
            assert json.loads(baseline.read_text()) == _report(seconds, threads)
            workers = int(option("-np")) - 1
            assert option("--scheduler") == "dynamic"
        path.write_text(json.dumps(_report(seconds, threads, workers)), encoding="utf-8")
        return 285 if workers else None

    monkeypatch.setattr(sweep, "_run", fake_run)
    assert sweep.main() == 0
    with (tmp_path / "results/benchmarks/test/summary.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    for (seconds, threads), serial, mpi in zip(
        (("2", "1"), ("2", "2"), ("5", "1"), ("5", "2")), rows[::2], rows[1::2],
    ):
        assert serial["scheduler"] == "sequential"
        assert serial["encode_efficiency_percent"] == serial["command_cpu_percent_gnu_time"] == ""
        assert mpi["target_segment_seconds"] == seconds
        assert mpi["ffmpeg_threads"] == threads
        assert mpi["actual_segment_count"] == "1"
        assert mpi["mpi_ranks"] == "5"
        assert mpi["active_workers"] == "1"
        assert float(mpi["encode_speedup"]) == 3.5
        assert float(mpi["encode_efficiency_percent"]) == 87.5
        assert float(mpi["end_to_end_speedup"]) == 2.25
        assert float(mpi["encode_seconds_for_80_percent_efficiency"]) == 35 / 3.2
        assert mpi["reached_80_percent_encode_efficiency"] == "True"
        assert float(mpi["total_worker_idle_seconds"]) == 31
        assert mpi["command_cpu_percent_gnu_time"] == "285"
        assert mpi["sequential_report"] == serial["report"]


def test_summary_withholds_speedup_for_mismatched_thread_setting():
    row = sweep.summary_row(
        _report(2, 1, workers=4), _report(2, 2),
        sweep.ROOT / "mpi.json", sweep.ROOT / "sequential.json", None,
    )
    assert row["comparison_status"] == "unavailable"
    assert row["encode_speedup"] is None
    assert row["reached_80_percent_encode_efficiency"] is None
    assert row["encode_wall_seconds"] == 10
