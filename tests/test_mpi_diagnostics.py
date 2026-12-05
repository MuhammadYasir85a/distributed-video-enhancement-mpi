import csv
import json
import shlex
import sys
from copy import deepcopy

import pytest

from scripts import diagnose_mpi_performance as diagnostics


@pytest.fixture
def pair():
    serial = {
        "mode": "sequential_segmented",
        "input_sha256": "source",
        "validation_mode": "fast",
        "validation": {"status": "passed"},
        "settings": {"threads": 2},
        "segment_count": 3,
        "segments": [
            {
                "segment_index": index,
                "start_seconds_from_first_frame": index * 3,
                "source_duration_exact": "3",
                "source_size_bytes": 100 + index,
                "encoded_video_packets": 90,
                "encoding_seconds": seconds,
            }
            for index, seconds in enumerate((4.0, 3.0, 2.0))
        ],
        "timings_seconds": {
            "encode_segments": 9.1, "sum_of_segment_encode_times": 9.0, "baseline_end_to_end": 13.0,
        },
    }
    mpi = deepcopy(serial)
    mpi["mode"] = "mpi_segmented"
    mpi["timings_seconds"] = {
        "encode_segments": 10.5, "sum_of_segment_encode_times": 15.0, "baseline_end_to_end": 15.0,
    }
    mpi["mpi"] = {
        "policy": "dynamic",
        "worker_count": 2,
        "total_ranks": 3,
        "dispatch_call_seconds": 0.02,
        "workers": [
            {"rank": 1, "assigned_segments": [0, 2], "completed_segments": [0, 2],
             "encoding_seconds": 10.0, "idle_seconds": 0.5},
            {"rank": 2, "assigned_segments": [1], "completed_segments": [1],
             "encoding_seconds": 5.0, "idle_seconds": 5.5},
        ],
    }
    for row, (seconds, rank, start) in zip(mpi["segments"], ((7.0, 1, 0.1), (5.0, 2, 0.2), (3.0, 1, 7.3))):
        row.update(
            encoding_seconds=seconds, worker_rank=rank, dispatched_after_dispatch_seconds=start - 0.01,
            started_after_dispatch_seconds=start, finished_after_dispatch_seconds=start + seconds,
        )
    return serial, mpi


def test_separates_work_inflation_imbalance_and_coordination(pair):
    summary, rows = diagnostics.diagnose(*pair)
    assert [row["slowdown_ratio"] for row in rows] == pytest.approx([7 / 4, 5 / 3, 3 / 2])
    encoding = summary["encoding"]
    assert encoding["mpi_worker_busy_seconds"] == 15
    assert encoding["mpi_worker_idle_seconds"] == 6
    assert encoding["worker_utilization_percent"] == pytest.approx(100 * 15 / (2 * 10.5))
    assert encoding["efficiency_percent"] == pytest.approx(100 * 9.1 / (2 * 10.5))
    assert summary["workers"][0]["between_encodes_seconds"] == pytest.approx(0.2)
    assert summary["imbalance"]["critical_worker_rank"] == 1
    assert summary["imbalance"]["active_worker_finish_spread_seconds"] == pytest.approx(5.1)
    assert summary["imbalance"]["busiest_worker_above_mean_work_seconds"] == 2.5
    assert summary["work_bounds"]["observed_mpi_cost_lower_bound_seconds"] == 7.5
    assert summary["work_bounds"]["sequential_cost_lower_bound_seconds"] == 4.5
    assert summary["oracle_simulation"]["status"] == "non_deployable_theoretical"
    assert summary["oracle_simulation"]["lpt_makespan_seconds"] == 5
    assert summary["coordination"]["measured_mpi_dispatch_call_seconds"] == 0.02
    assert summary["coordination"]["last_worker_finish_to_encode_end_seconds"] == pytest.approx(0.2)
    assert summary["coordination"]["synchronization_overhead_seconds"] is None
    assert summary["pipeline"]["mpi_outside_encoding_seconds"] == 4.5


def test_rejects_incompatible_and_incomplete_reports(pair):
    serial, mpi = pair
    with pytest.raises(ValueError, match="validation modes differ"):
        diagnostics.diagnose(serial, {**mpi, "validation_mode": "strict"})
    with pytest.raises(ValueError, match="input_sha256"):
        diagnostics.diagnose(serial, {**mpi, "input_sha256": "different"})
    mpi["segments"][0]["encoded_video_packets"] -= 1
    with pytest.raises(ValueError, match="packet count differs"):
        diagnostics.diagnose(serial, mpi)
    mpi["segments"][0]["encoded_video_packets"] += 1
    mpi["mpi"]["workers"][0]["assigned_segments"] = [0, 0]
    with pytest.raises(ValueError, match="worker rank 1"):
        diagnostics.diagnose(serial, mpi)


def test_cli_writes_separate_reports_and_checks_resource_provenance(tmp_path, monkeypatch, pair):
    paths = [tmp_path / "sequential.json", tmp_path / "dynamic-2w.json"]
    logs = tmp_path / "logs"
    logs.mkdir()
    for path, report in zip(paths, pair):
        path.write_text(json.dumps(report))
        (logs / f"{path.stem}.log").write_text(
            f"/usr/bin/time -v python3 --report {shlex.quote(str(path))}\n"
            "\tPercent of CPU this job got: 225%\n\tUser time (seconds): 6.0\n"
            "\tSystem time (seconds): 2.0\n\tVoluntary context switches: 90\n"
            "\tInvoluntary context switches: 32\n\tExit status: 0\n"
        )
    with pytest.raises(ValueError, match="different benchmark report"):
        diagnostics.read_time_log(logs / "sequential.log", paths[1])

    output = tmp_path / "diagnostic"
    monkeypatch.setattr(sys, "argv", [
        "diagnose_mpi_performance", *map(str, paths), "--logs", str(logs), "--output-dir", str(output),
    ])
    assert diagnostics.main() == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["cpu_resources"]["mpi"]["cpu_percent"] == 225
    assert summary["cpu_resources"]["mpi"]["involuntary_switches_per_cpu_second"] == 4
    with (output / "segments.csv").open(newline="") as file:
        assert [row["segment_index"] for row in csv.DictReader(file)] == ["0", "1", "2"]
    assert diagnostics.main() == 1
    assert [json.loads(path.read_text()) for path in paths] == list(pair)
