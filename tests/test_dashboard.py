"""Checks for offline report ingestion, evidence rules, and dashboard calculations."""

import csv
import json
from copy import deepcopy

import pytest

from scripts import generate_dashboard as dashboard


def report(tmp_path, *, mode="sequential_segmented", suffix="serial", duration=30.021,
           encode=36.94, total=132.87, source_hash="a" * 64, worker_count=2):
    path = tmp_path / f"{suffix}.json"
    return dashboard.Report(path, {
        "mode": mode,
        "input_sha256": source_hash,
        "ffmpeg_version": "ffmpeg fixture",
        "timing_scope": "segmented_fixture",
        "settings": {"width": 1280, "height": 720, "threads": 2},
        "target_segment_seconds": 5,
        "segment_count": 1,
        "input": {"width": 3840, "resolution": "3840x2160", "duration_seconds": duration},
        "output": {"file_size_bytes": 14_200_000},
        "segments": [{"segment_index": 0, "source_duration_exact": "5", "source_size_bytes": 100,
                      "encoding_seconds": encode, "worker_rank": 1}],
        "validation": {
            "encoded_packet_order": "passed", "decoded_frame_timeline": "passed",
            "aac_audio_timing_and_continuity": "passed", "full_output_decode": "passed",
            "validated_video_frames": 1800,
        },
        "timings_seconds": {"encode_segments": encode, "baseline_end_to_end": total,
                            "sum_of_segment_encode_times": 44, "quality_evaluation": None},
        "mpi": {"worker_count": worker_count, "total_ranks": worker_count + 1,
                "policy": "static_contiguous", "concurrent_encoding_observed": True},
    }, path.with_suffix(".segments.csv"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_read_json_and_csv_for_both_report_schemas(tmp_path):
    bench, compression = tmp_path / "benchmarks", tmp_path / "compression" / "run-a"
    bench.mkdir()
    compression.mkdir(parents=True)
    item = report(bench)
    item.path.write_text(json.dumps(item.data))
    write_csv(item.csv_path, item.data["segments"])

    exp = {
        "experiment_id": "A", "status": "success", "output": {"file_size_bytes": 500},
        "quality": {"psnr_db": "inf", "ssim": 1.0},
        "timings_seconds": {"encoding": 2.1, "quality_evaluation": None},
    }
    (compression / "report.json").write_text(json.dumps({"run_id": "run-a", "experiments": [exp]}))
    write_csv(compression / "summary.csv", [{
        "experiment_id": "A", "status": "success", "output_size_bytes": 500,
        "encoding_seconds": "2.10000000000001", "psnr_db": "inf", "ssim": 1,
    }])

    benchmark_runs, compression_runs, notices = dashboard.load_reports(tmp_path)
    assert benchmark_runs[0].csv_checked and compression_runs[0].csv_checked
    assert not notices


def test_missing_and_mismatched_csv_keep_json_values(tmp_path):
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    item = report(bench)
    item.path.write_text(json.dumps(item.data))
    (bench / "broken.json").write_text("{")
    write_csv(item.csv_path, [{**item.data["segments"][0], "encoding_seconds": 999}])
    runs, _, notices = dashboard.load_reports(tmp_path)
    assert len(runs) == 1 and not runs[0].csv_checked
    assert len(notices) == 2
    assert runs[0].data["segments"][0]["encoding_seconds"] == 36.94

    item.csv_path.unlink()
    runs, _, notices = dashboard.load_reports(tmp_path)
    assert len(runs) == 1 and any("missing" in line for line in notices)


def test_speedup_and_efficiency_use_wall_time_and_workers(tmp_path):
    serial = report(tmp_path, encode=36, total=132)
    mpi = report(tmp_path, mode="mpi_segmented", suffix="mpi", encode=24, total=120)
    metrics = dashboard.comparison(serial, mpi)
    assert metrics["encode_only"] == 1.5
    assert metrics["encode_efficiency"] == 0.75
    assert metrics["end_to_end"] == pytest.approx(1.1)
    assert metrics["end_to_end_efficiency"] == pytest.approx(0.55)


@pytest.mark.parametrize("change", ["duration", "sha", "cuts", "validation", "timing_scope", "wall", "ranks"])
def test_rejects_mixed_inputs_or_incomplete_comparisons(tmp_path, change):
    serial = report(tmp_path)
    mpi = report(tmp_path, mode="mpi_segmented", suffix="mpi")
    if change == "duration":
        mpi.data["input"]["duration_seconds"] = 588.721
    elif change == "sha":
        mpi.data["input_sha256"] = "b" * 64
    elif change == "cuts":
        mpi.data["segments"][0]["source_duration_exact"] = "6"
    elif change == "validation":
        del mpi.data["validation"]["full_output_decode"]
    elif change == "timing_scope":
        serial.data["timing_scope"] = None
    elif change == "wall":
        mpi.data["timings_seconds"]["encode_segments"] = None
    else:
        mpi.data["mpi"]["total_ranks"] = 2
    assert dashboard.comparison(serial, mpi) is None
    assert not dashboard.matched_groups([serial, mpi])


def test_render_includes_separate_workloads_and_no_placeholder_results(tmp_path):
    serial = report(tmp_path)
    full = report(tmp_path, suffix="full", duration=588.721, encode=712, total=2561, source_hash=None)
    mpi = report(tmp_path, mode="mpi_segmented", suffix="mpi", encode=24.35, total=121.89)
    incomplete = report(tmp_path, duration=30.0, suffix="unconfirmed")
    del incomplete.data["validation"]["aac_audio_timing_and_continuity"]
    page = dashboard.render_dashboard([serial, full, mpi, incomplete], [], [], tmp_path / "index.html")
    assert "588.721 s" in page and "30.021 s" in page
    assert "1.517×" in page
    scheduling = page.split('<section id="scheduling"')[1].split('</section>')[0]
    assert scheduling.count("Not measured") == 3
    assert "<th scope=\"row\">Guided (GSS)</th><td>Not measured</td>" in scheduling
    assert "Unconfirmed" in page
    assert "No compression reports are available" in page
    assert "<script" not in page and "https://" not in page
    assert "2561" not in page.split('<section id="mpi"')[1].split('</section>')[0]


def test_missing_numbers_and_untrusted_report_labels_are_safe(tmp_path):
    assert dashboard.fmt(None) == "—"
    assert dashboard.fmt(float("nan")) == "—"
    assert dashboard.fmt(False) == "—"
    assert dashboard.fmt(0, 2) == "0.00"
    original = report(tmp_path)
    candidate = report(tmp_path, mode="mpi_segmented", suffix="<script>bad</script>")
    candidate.data = deepcopy(candidate.data)
    page = dashboard.render_dashboard([original, candidate], [], ["<script>bad</script>"], tmp_path / "index.html")
    assert "<script>bad</script>" not in page
    assert "&lt;script&gt;bad&lt;/script&gt;" in page


def test_fast_checks_are_comparable_only_to_fast_checks(tmp_path):
    serial = report(tmp_path)
    mpi = report(tmp_path, mode="mpi_segmented", suffix="mpi", encode=24, total=100)
    checks = dict.fromkeys(
        ["encoded_packet_order", "segment_completeness", "output_stream_properties",
         "audio_stream_properties", "duration", "status"], "passed",
    )
    mpi.data.update(validation_mode="fast", validation={**checks, "full_output_decode": "not_run"})
    assert dashboard.validation_label(mpi) == "Passed · fast checks"
    assert dashboard.comparison(serial, mpi) is None
    serial.data.update(validation_mode="fast", validation=mpi.data["validation"])
    assert dashboard.comparison(serial, mpi) is not None
    assert not dashboard.verified(mpi)


def test_guided_report_displays_measured_policy_and_chunk_assignments(tmp_path):
    run = report(tmp_path, mode="mpi_segmented")
    run.data["mpi"].update(policy="guided", assigned_chunks=[{
        "chunk_id": 0, "worker_rank": 1, "segment_ids": [0, 1],
        "remaining_before_dispatch": 4, "dispatched_after_dispatch_seconds": 0.015,
    }])
    page = dashboard.render_dashboard([run], [], [], tmp_path / "index.html")
    assert '<th scope="row">Guided (GSS)</th><td>Measured</td>' in page
    assert '<h3>Assigned chunks</h3>' in page
    assert '<td>0, 1</td><td>4</td><td>0.015 s</td>' in page
