"""Build an offline performance dashboard from recorded benchmark artifacts."""

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path
from string import Template
from urllib.parse import quote

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mpi_transcode import compare_speedup


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("dashboard_template.html")
POLICIES = {
    "Static block": {"static", "static_block", "static_contiguous"},
    "Block-cyclic": {"block_cyclic", "blockcyclic"},
    "Dynamic": {"dynamic", "dynamic_task", "dynamic_scheduling"},
    "Guided (GSS)": {"guided", "gss", "guided_self_scheduling"},
}


@dataclass
class Report:
    path: Path
    data: dict
    csv_path: Path
    csv_checked: bool = False


def number(value):
    """Normalize finite JSON or CSV values without silently converting missing data to zero."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def fmt(value, digits=2, unit=""):
    value = number(value)
    return "—" if value is None else f"{value:,.{digits}f}{unit}"


def text(value):
    return escape(str(value)) if value is not None else "—"


def obj(value):
    return value if isinstance(value, dict) else {}


def items(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _aligned_csv(payload, rows, is_compression):
    if is_compression:
        original = items(payload.get("experiments"))
        identifier = "experiment_id"

        def fields(row):
            quality, timing = obj(row.get("quality")), obj(row.get("timings_seconds"))
            return {
                "status": row.get("status"),
                "output_size_bytes": obj(row.get("output")).get("file_size_bytes"),
                "encoding_seconds": timing.get("encoding"),
                "quality_evaluation_seconds": timing.get("quality_evaluation"),
                "psnr_db": quality.get("psnr_db"), "ssim": quality.get("ssim"),
            }
    else:
        original = items(payload.get("segments"))
        identifier = "segment_index"

        def fields(row):
            return {key: row.get(key) for key in (
                "source_duration_exact", "encoding_seconds", "worker_rank",
                "dispatched_after_dispatch_seconds",
                "started_after_dispatch_seconds", "finished_after_dispatch_seconds",
                "encoded_video_packets", "chunk_id",
            )}

    def equals(expected, cell):
        if expected is None:
            return cell in (None, "")
        if isinstance(expected, (int, float)):
            value = number(cell)
            return value is not None and math.isclose(expected, value, rel_tol=1e-10, abs_tol=1e-12)
        return str(expected) == cell

    indexed = {row.get(identifier): row for row in rows}
    if not original or len(indexed) != len(rows) or len(rows) != len(original):
        return False
    for row in original:
        csv_row = indexed.get(str(row.get(identifier)))
        if csv_row is None or any(not equals(value, csv_row.get(key)) for key, value in fields(row).items()):
            return False
    return True


def load_reports(root: Path):
    """Discover segmented benchmark and compression reports and audit companion CSVs."""
    benchmarks, compression, notices = [], [], []
    for name, destination in (("benchmarks", benchmarks), ("compression", compression)):
        for path in sorted((root / name).rglob("*.json")):
            short = path.relative_to(root).as_posix()
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                notices.append(f"{short}: could not read JSON ({exc}).")
                continue
            if not isinstance(data, dict):
                notices.append(f"{short}: expected a JSON object.")
                continue
            is_compression = name == "compression"
            if ((is_compression and not isinstance(data.get("experiments"), list))
                    or (not is_compression and data.get("mode") not in ("sequential_segmented", "mpi_segmented"))):
                notices.append(f"{short}: unsupported report schema.")
                continue
            csv_path = path.with_name("summary.csv") if is_compression else path.with_suffix(".segments.csv")
            report = Report(path, data, csv_path)
            if csv_path.is_file():
                try:
                    with csv_path.open(encoding="utf-8", newline="") as file:
                        report.csv_checked = _aligned_csv(data, list(csv.DictReader(file)), is_compression)
                    if not report.csv_checked:
                        notices.append(f"{short}: companion CSV differs or is incomplete. Showing JSON values.")
                except (OSError, ValueError, csv.Error) as exc:
                    notices.append(f"{short}: companion CSV could not be checked ({exc}).")
            else:
                notices.append(f"{short}: companion CSV is missing. Showing JSON values.")
            destination.append(report)
    return benchmarks, compression, notices


def verified(report):
    checks = obj(report.data.get("validation"))
    audio = checks.get("aac_audio_timing_and_continuity", checks.get("source_audio_packets_and_timestamps"))
    frames = number(checks.get("validated_video_frames"))
    return frames is not None and frames > 0 and audio == "passed" and all(
        checks.get(key) == "passed"
        for key in ("encoded_packet_order", "decoded_frame_timeline", "full_output_decode")
    )


def validation_label(report):
    if verified(report) and report.data.get("validation_mode", "strict") == "strict":
        return "Verified · strict"
    checks = obj(report.data.get("validation"))
    if (report.data.get("validation_mode") == "fast" and checks.get("status") == "passed"
            and checks.get("full_output_decode") == "not_run" and all(
                checks.get(key) == "passed" for key in (
                    "encoded_packet_order", "segment_completeness", "output_stream_properties",
                    "audio_stream_properties", "duration",
                )
            )):
        return "Passed · fast checks"
    return "Unconfirmed"


def workers(report):
    mpi = obj(report.data.get("mpi"))
    p, ranks = number(mpi.get("worker_count")), number(mpi.get("total_ranks"))
    if p is not None and p >= 1 and p.is_integer() and ranks == p + 1:
        return int(p)
    return None


def comparison(serial, mpi):
    """Require report-confirmed validation and the same exact workload and timing scope."""
    a, b = serial.data, mpi.data
    if a.get("mode") != "sequential_segmented" or b.get("mode") != "mpi_segmented":
        return None
    duration = number(obj(a.get("input")).get("duration_seconds"))
    if (validation_label(serial) == "Unconfirmed" or validation_label(mpi) == "Unconfirmed"
            or workers(mpi) is None
            or not all(a.get(key) for key in ("input_sha256", "settings", "timing_scope", "ffmpeg_version"))
            or not number(a.get("target_segment_seconds")) or not items(a.get("segments"))
            or duration is None or duration <= 0 or duration != number(obj(b.get("input")).get("duration_seconds"))):
        return None
    try:
        speedup = compare_speedup(a, b)
    except (TypeError, AttributeError, OverflowError):
        return None
    if speedup.get("status") != "available":
        return None
    p = workers(mpi)
    return {**speedup, "encode_efficiency": speedup["encode_only"] / p,
            "end_to_end_efficiency": speedup["end_to_end"] / p}


def matched_groups(reports):
    groups = []
    for serial in reports:
        if serial.data.get("mode") != "sequential_segmented":
            continue
        matches = [(mpi, ratios) for mpi in reports if (ratios := comparison(serial, mpi)) is not None]
        if matches:
            groups.append((serial, sorted(matches, key=lambda row: (workers(row[0]), row[0].path.name))))
    return groups


def _time(report, key):
    return number(obj(report.data.get("timings_seconds")).get(key))


def _mb(metadata):
    value = number(obj(metadata).get("file_size_bytes"))
    return None if value is None else value / 1_000_000


def _source(report, destination):
    def href(path):
        return quote(os.path.relpath(path, destination.parent))

    link = f'<a href="{href(report.path)}">{text(report.path.name)}</a>'
    if report.csv_checked:
        link += f' <a href="{href(report.csv_path)}">CSV</a>'
    return f'<p class="source">{link}</p>'


def _label(report):
    if report.data.get("mode") == "sequential_segmented":
        return "Sequential"
    p = workers(report)
    policy = obj(report.data.get("mpi")).get("policy")
    name = next((label for label, aliases in POLICIES.items() if policy in aliases), "MPI")
    return f"{name} · {p} worker{'s' if p != 1 else ''}" if p else f"{name} · ranks unavailable"


def _table(headers, rows):
    head = "".join(f'<th scope="col">{text(h)}</th>' for h in headers)
    body = "".join(
        "<tr>" + "".join(
            f'<th scope="row">{text(cell)}</th>' if i == 0 else f'<td>{text(cell)}</td>'
            for i, cell in enumerate(row)
        ) + "</tr>" for row in rows
    )
    return f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _bar_chart(title, rows, unit, caption, digits=2):
    """Render actual zero-based scales and keep exact values visible beside bars."""
    values = [value for _, value, _ in rows if value is not None and value >= 0]
    peak = max(values, default=0)
    if peak:
        step = 10 ** math.floor(math.log10(peak / 3))
        scale = math.ceil(peak / (step * 4)) * step * 4
    else:
        scale = 1
    bars = []
    for label, value, color in rows:
        valid = value is not None and value >= 0
        width = (100 * value / scale) if valid else 0
        bars.append(
            f'<div class="bar-row"><span>{text(label)}</span>'
            f'<div class="track" aria-hidden="true"><i class="{color}" style="width:{width:.5f}%"></i></div>'
            f'<strong>{fmt(value if valid else None, digits, f" {unit}")}</strong></div>'
        )
    tick_digits = max(0, -math.floor(math.log10(scale / 4)))
    ticks = "".join(f"<span>{fmt(scale * tick / 4, tick_digits)}</span>" for tick in range(5)) if peak else ""
    return (
        f'<figure class="surface chart"><h3>{text(title)}</h3>'
        f'<div class="bars">{"".join(bars)}<div class="axis" aria-hidden="true">{ticks}</div></div>'
        f'<figcaption>{text(caption)}</figcaption></figure>'
    )


def _kpi(value, label):
    return f'<div class="kpi"><strong>{text(value)}</strong><span>{text(label)}</span></div>'


def _benchmark_section(groups, destination):
    if not groups:
        return '<p class="empty">No sequential and MPI reports match for a verified speedup comparison.</p>'
    sections = []
    for serial, matches in groups:
        runs = [serial, *(report for report, _ in matches)]
        duplicate_labels = len(set(map(_label, runs))) != len(runs)
        bars = [
            (_label(report) if i == 0 or not duplicate_labels else f"{_label(report)} · {report.path.stem}",
             report, "neutral" if i == 0 else "blue" if i == 1 else "teal")
            for i, report in enumerate(runs)
        ]
        chart_specs = [
            ("Encoding wall time", "encode_segments", "Elapsed encode stage. The MPI timing includes dispatch and collection."),
            ("End-to-end pipeline time", "baseline_end_to_end", "From setup through final validation. Quality scoring and MPI launcher time are separate."),
        ]
        charts = "".join(_bar_chart(title, [
            (label, _time(run, key), color) for label, run, color in bars
        ], "s", caption) for title, key, caption in chart_specs)
        speed_rows = []
        for report, ratios in matches:
            speed_rows.append((
                _label(report) if not duplicate_labels else report.path.stem, workers(report),
                obj(report.data.get("mpi")).get("total_ranks"),
                fmt(ratios["encode_only"], 3, "×"), fmt(ratios["encode_efficiency"] * 100, 1, "%"),
                fmt(ratios["end_to_end"], 3, "×"), fmt(ratios["end_to_end_efficiency"] * 100, 1, "%"),
            ))
        input_info = obj(serial.data.get("input"))
        profile = validation_label(serial)
        cache = obj(serial.data.get("segmentation_cache")).get("status", "not recorded")
        scaling = _bar_chart("Encode speedup by scheduler and worker count", [
            (_label(run), ratios["encode_only"], "teal") for run, ratios in matches
        ], "×", "Each bar uses this group's matching sequential encode wall time.", digits=3)
        sections.append(
            f'<p class="context">{fmt(input_info.get("duration_seconds"), 3, " s")} input · '
            f'{text(input_info.get("resolution"))} source · {text(serial.data.get("segment_count"))} segments · '
            f'{text(obj(serial.data.get("settings")).get("threads"))} FFmpeg threads per encoder · '
            f'{text(profile)} · cache {text(cache)}</p>'
            f'<div class="chart-grid">{charts}</div><div class="scaling">{scaling}</div>'
            '<div class="surface panel"><h3>Speedup and efficiency</h3>'
            + _table(("Run", "Workers", "MPI processes", "Encode speedup", "Encode efficiency",
                      "End-to-end speedup", "End-to-end efficiency"), speed_rows)
            + '<p class="note">Speedup divides the matching sequential wall time by MPI wall time. Efficiency divides that speedup by the MPI worker count; rank 0 is counted only in total processes.</p>'
            + "".join(_source(report, destination) for report in runs) + "</div>"
        )
    return "".join(sections)


def _worker_section(benchmarks, destination):
    mpi = [report for report in benchmarks if report.data.get("mode") == "mpi_segmented"]
    if not mpi:
        return '<p class="empty">No MPI worker reports are available.</p>'
    panels = []
    for index, report in enumerate(sorted(mpi, key=lambda r: (-(workers(r) or 0), r.path.name))):
        metadata = obj(report.data.get("mpi"))
        rows, summary = items(report.data.get("segments")), items(metadata.get("workers"))
        wall = _time(report, "encode_segments")
        end_times = [value for row in rows if (value := number(row.get("finished_after_dispatch_seconds"))) is not None]
        domain = max([wall or 0, *end_times])
        lanes, table_rows, balance, worker_rows = [], [], [], []
        for item in sorted(summary, key=lambda row: number(row.get("rank")) or 0):
            rank = item.get("rank")
            color = "blue" if len(balance) % 2 == 0 else "teal"
            balance.append((f"Rank {rank}", number(item.get("encoding_seconds")), color))
            utilization = number(item.get("utilization"))
            worker_rows.append((
                f"Rank {rank}", fmt(item.get("busy_seconds", item.get("encoding_seconds")), 3, " s"),
                fmt(item.get("idle_seconds"), 3, " s"),
                fmt(utilization * 100, 1, "%") if utilization is not None else "—",
            ))
            bands = []
            for row in rows:
                if row.get("worker_rank") != rank:
                    continue
                start = number(row.get("started_after_dispatch_seconds"))
                end = number(row.get("finished_after_dispatch_seconds"))
                segment = row.get("segment_index")
                if domain > 0 and start is not None and end is not None and 0 <= start < end <= domain:
                    bands.append(
                        f'<span class="band {color}" style="left:{100*start/domain:.5f}%;width:{100*(end-start)/domain:.5f}%" '
                        f'title="Segment {text(segment)} · {fmt(start, 3)}–{fmt(end, 3)} s">S{text(segment)}</span>'
                    )
                table_rows.append((
                    f"Segment {segment}", rank, fmt(row.get("source_duration_seconds"), 3, " s"),
                    fmt(row.get("encoding_seconds"), 3, " s"),
                    fmt(row.get("dispatched_after_dispatch_seconds"), 3, " s"),
                    fmt(start, 3, " s"), fmt(end, 3, " s"),
                ))
            lanes.append(f'<div class="lane-row"><span>Rank {text(rank)}</span><div class="lane">{"".join(bands)}</div></div>')
        axis = "".join(f'<span>{fmt(domain * i / 4, 1, " s")}</span>' for i in range(5))
        timeline = (
            f'<figure class="surface timeline"><h3>Segment timeline</h3>{"".join(lanes)}'
            f'<div class="timeline-axis">{axis}</div><figcaption>Seconds after coordinator dispatch. Overlapping bars on different ranks show simultaneous encoding.</figcaption></figure>'
            if lanes and end_times else '<p class="empty">Worker interval timestamps are unavailable.</p>'
        )
        observed = metadata.get("concurrent_encoding_observed")
        status = ("Overlap observed" if observed is True else
                  "No overlap reported" if observed is False else "Overlap unavailable")
        chunks = items(metadata.get("assigned_chunks"))
        chunk_table = ""
        if chunks:
            chunk_table = '<h3>Assigned chunks</h3>' + _table(
                ("Chunk", "Rank", "Segment IDs", "Pending before dispatch", "Dispatch time"),
                [(
                    row.get("chunk_id"), row.get("worker_rank"),
                    ", ".join(map(str, row.get("segment_ids") or [])),
                    row.get("remaining_before_dispatch"),
                    fmt(row.get("dispatched_after_dispatch_seconds"), 3, " s"),
                ) for row in chunks],
            )
        panels.append(
            f'<details class="run-panel"{" open" if index == 0 else ""}><summary><span>{text(_label(report))} · '
            f'{text(metadata.get("total_ranks"))} processes</span><span class="status">{status}</span></summary>'
            '<div class="run-body"><p class="context">'
            f'{fmt(obj(report.data.get("input")).get("duration_seconds"), 3, " s")} input · '
            f'{text(report.path.stem)} · {text(validation_label(report))}</p>'
            f'<div class="chart-grid">{timeline}'
            + _bar_chart("Worker workload", balance, "s", "Sum of encode times on each rank. Worker totals can exceed wall time when ranks overlap.")
            + "</div>" + _table(("Worker", "Busy", "Idle or waiting", "Encode utilization"), worker_rows)
            + chunk_table
            + _table(("Segment", "Rank", "Source length", "Encode time", "Dispatch", "Start", "Finish"), table_rows)
            + _source(report, destination) + "</div></details>"
        )
    return "".join(panels)


def _compression_section(reports, destination):
    if not reports:
        return '<p class="empty">No compression reports are available.</p>'
    panels = []
    ordered = sorted(reports, key=lambda r: (-len(items(r.data.get("experiments"))), r.path.as_posix()))
    for index, report in enumerate(ordered):
        rows, sizes = [], []
        for exp in sorted(items(report.data.get("experiments")), key=lambda row: str(row.get("experiment_id"))):
            config, quality, timing = (obj(exp.get(key)) for key in ("settings", "quality", "timings_seconds"))
            size = _mb(exp.get("output"))
            config_id = exp.get("experiment_id")
            psnr = "∞" if quality.get("psnr_db") == "inf" else fmt(quality.get("psnr_db"), 2)
            sizes.append((config_id, size, "teal" if config_id == "B" else "blue"))
            rows.append((
                config_id, config.get("preset"), config.get("crf"), fmt(size, 2),
                fmt(timing.get("encoding"), 2), fmt(timing.get("quality_evaluation"), 2),
                psnr, fmt(quality.get("ssim"), 5), quality.get("compared_frames"),
                exp.get("status"),
            ))
        info = obj(obj(report.data.get("effective_input")).get("metadata"))
        recorded_source = obj(obj(report.data.get("source")).get("metadata")).get("input_path")
        source_name = Path(recorded_source).name if isinstance(recorded_source, str) else None
        source_name = "Big Buck Bunny" if source_name == "benchmark.mp4" else source_name
        source_label = f'{text(source_name)} · ' if source_name else ""
        panels.append(
            f'<details class="run-panel"{" open" if index == 0 else ""}>'
            f'<summary><span>{text(report.data.get("run_id", report.path.parent.name))} · '
            f'{len(rows)} recorded configuration{"s" if len(rows) != 1 else ""}</span></summary>'
            f'<div class="run-body"><p class="context">{source_label}{text(info.get("resolution"))} source · '
            f'{fmt(info.get("duration_seconds"), 3, " s")} clip</p>'
            + _bar_chart("Output MP4 size", sizes, "MB", "Compare CRF within A/B/C and preset within B/D/E. Use the quality scores beside file size.")
            + _table(("Config", "Preset", "CRF", "Size (MB)", "Encode (s)", "Quality (s)",
                      "PSNR (dB)", "SSIM", "Frames compared", "Run status"), rows)
            + _source(report, destination) + "</div></details>"
        )
    return "".join(panels)


STAGES = (
    ("Setup", "setup", "neutral"),
    ("Split and verify input", "split_and_verify_source_segments", "blue"),
    ("Encode segments", "encode_segments", "teal"),
    ("Check encoded segments", "validate_encoded_segments", "violet"),
    ("Merge", "merge", "amber"),
    ("Validate output", "validate_output", "navy"),
)


def _full_section(full, destination):
    if full is None:
        return '<p class="empty">No full-length sequential 4K report was found.</p>'
    data = full.data
    total = _time(full, "baseline_end_to_end")
    stages = [(label, _time(full, key), color) for label, key, color in STAGES]
    bars = ""
    if total and total > 0 and all(value is not None and value >= 0 for _, value, _ in stages):
        bars = '<div class="stage-stack" aria-hidden="true">' + "".join(
            f'<i class="{color}" style="width:{100*value/total:.5f}%" title="{text(label)} · {fmt(value, 2, " s")}"></i>'
            for label, value, color in stages
        ) + "</div>"
    legend = "".join(
        f'<li><i class="{color}"></i><span>{text(label)}</span><strong>{fmt(value, 2, " s")}</strong></li>'
        for label, value, color in stages
    )
    input_info, output_info = obj(data.get("input")), obj(data.get("output"))
    size_reduction = number(obj(data.get("compression")).get("file_size_reduction_percent"))
    return (
        f'<p class="context">{fmt(input_info.get("duration_seconds"), 3, " s")} full reference · '
        f'{text(data.get("segment_count"))} keyframe-aligned segments · sequential only</p>'
        '<div class="kpi-grid">'
        + _kpi(fmt(total, 2, " s"), "End-to-end pipeline")
        + _kpi(fmt(_time(full, "encode_segments"), 2, " s"), "Encoding wall time")
        + _kpi(fmt(obj(data.get("validation")).get("validated_video_frames"), 0), "Frames reported by validator")
        + '</div><div class="surface panel"><h3>Time by stage</h3>' + bars + f'<ul class="stage-list">{legend}</ul>'
        + f'<p class="note">{fmt(_mb(input_info), 2, " MB")} input · {fmt(_mb(output_info), 2, " MB")} output'
        + (f' · {fmt(size_reduction, 2, "%")} smaller' if size_reduction is not None and size_reduction >= 0 else "")
        + '. The file-size change includes 4K-to-720p downscaling and audio/video encoding. '
        + ('Optional quality scoring was not reported for this run.' if data.get("quality") is None
           else f'Optional quality scoring took {fmt(_time(full, "quality_evaluation"), 2, " s")} separately.')
        + "</p>" + _source(full, destination) + "</div>"
    )


def _bottleneck(full):
    if full is None:
        return '<p class="empty">A full-length sequential report is needed for this breakdown.</p>'
    total, encode = _time(full, "baseline_end_to_end"), _time(full, "encode_segments")
    split, validate = _time(full, "split_and_verify_source_segments"), _time(full, "validate_output")
    if None in (total, encode, split, validate) or not 0 < encode < total or not 0 <= split + validate <= total:
        return '<p class="empty">Stage timings are incomplete. No bottleneck estimate is available.</p>'
    return (
        f'<div class="callout"><strong>{fmt(100*(split+validate)/total, 1, "%")}</strong>'
        '<div><h3>Of full-run time went to splitting and final validation</h3>'
        f'<p>Encoding accounts for {fmt(100*encode/total, 1, "%")}. If the other stages stay fixed, '
        f'perfectly accelerating encoding alone would cap end-to-end speedup at about '
        f'<strong>{fmt(total/(total-encode), 2, "×")}</strong> for this workload. This is a theoretical ceiling, not a measured full-run MPI result.</p></div></div>'
    )


def _optimization(benchmarks, destination):
    def manifest(report):
        return [
            (row.get("segment_index"), row.get("source_duration_exact"), row.get("source_size_bytes"))
            for row in items(report.data.get("segments"))
        ]

    old = [r for r in benchmarks if r.data.get("timing_scope") == "segmented_setup_through_validation_v1"]
    new = [r for r in benchmarks if r.data.get("timing_scope") == "segmented_setup_through_validation_v2"]
    for after in new:
        a = after.data
        if (a.get("mode") != "sequential_segmented" or not a.get("input_sha256")
                or validation_label(after) != "Verified · strict"
                or obj(a.get("segmentation_cache")).get("status") != "disabled"):
            continue
        for before in old:
            b = before.data
            if (b.get("mode") != "sequential_segmented" or validation_label(before) != "Verified · strict"
                    or any(a.get(key) != b.get(key) for key in (
                        "input_sha256", "settings", "ffmpeg_version", "target_segment_seconds", "segment_count",
                    ))
                    or not manifest(after) or manifest(before) != manifest(after)):
                continue
            keys = (("Split and source checks", "split_and_verify_source_segments"),
                    ("Encoding", "encode_segments"), ("Final validation", "validate_output"),
                    ("End-to-end", "baseline_end_to_end"))
            return (
                '<div class="surface panel"><h3>Strict pipeline before and after</h3>'
                + _table(("Stage", "Earlier pipeline", "Optimized pipeline"), [
                    (label, fmt(_time(before, key), 2, " s"), fmt(_time(after, key), 2, " s"))
                    for label, key in keys
                ])
                + '<p class="note">Same input hash, segment cuts, and encoding settings. These are individual measured runs.</p>'
                + _source(before, destination) + _source(after, destination) + '</div>'
            )
    return '<p class="empty">Before/after strict comparison: Not measured for a matching input and segment manifest.</p>'


def _schedule(reports, groups):
    matched = {report.path: value for _, matches in groups for report, value in matches}
    rows = []
    for label, aliases in POLICIES.items():
        candidates = [
            report for report in reports if report.data.get("mode") == "mpi_segmented"
            and str(obj(report.data.get("mpi")).get("policy", "")).lower().replace("-", "_") in aliases
        ]
        valid = [report for report in candidates if validation_label(report) != "Unconfirmed"]
        if valid:
            ranks = sorted({p for report in valid if (p := workers(report)) is not None})
            comparable = sum(r.path in matched for r in valid)
            profiles = ", ".join(sorted({str(r.data.get("validation_mode", "strict")) for r in valid}))
            rows.append((label, "Measured", ", ".join(map(str, ranks)) or "—",
                         f"{len(valid)} run(s) with checks passed; {comparable} matched; {profiles}"))
        elif candidates:
            rows.append((label, "Validation unconfirmed", "—", "A report exists without confirmed validation."))
        else:
            rows.append((label, "Not measured", "—", "No benchmark report found"))
    return _table(("Policy", "Report status", "MPI workers", "Evidence"), rows)


def _validation(benchmarks, destination):
    if not benchmarks:
        return '<p class="empty">No benchmark reports are available.</p>'
    rows = []
    links = []
    for report in benchmarks:
        data, checks = report.data, obj(report.data.get("validation"))
        frame_display = fmt(checks.get("validated_video_frames"), 0)
        if data.get("validation_mode") == "fast":
            reported_frames = obj(checks.get("frame_count_evidence")).get("output_reported_frames")
            if number(reported_frames) is not None:
                frame_display = fmt(reported_frames, 0) + " (metadata)"
        quality = obj(data.get("quality"))
        psnr = "∞" if quality.get("psnr_db") == "inf" else fmt(quality.get("psnr_db"), 2)
        audio = checks.get("aac_audio_timing_and_continuity", checks.get("source_audio_packets_and_timestamps"))
        if audio is None and checks.get("audio_stream_properties") == "passed":
            audio = "Passed · stream properties"
        decode = checks.get("full_output_decode")
        rows.append((
            report.path.stem, fmt(obj(data.get("input")).get("duration_seconds"), 3, " s"),
            frame_display, audio, "Not run" if decode == "not_run" else decode,
            validation_label(report),
            fmt(_time(report, "encode_segments"), 2, " s"),
            fmt(_time(report, "baseline_end_to_end"), 2, " s"),
            fmt(_time(report, "quality_evaluation"), 2, " s"),
            psnr, fmt(quality.get("ssim"), 5),
        ))
        links.append(_source(report, destination))
    return _table(("Report", "Input duration", "Frame evidence", "Audio check", "Decode check", "Validation",
                   "Encode wall", "End-to-end", "Quality time", "PSNR (dB)", "SSIM"), rows) + "".join(links)


def render_dashboard(benchmarks, compression, notices, output):
    groups = matched_groups(benchmarks)
    full = max(
        (report for report in benchmarks if report.data.get("mode") == "sequential_segmented"
         and (number(obj(report.data.get("input")).get("width")) or 0) >= 3840
         and (number(obj(report.data.get("input")).get("duration_seconds")) or 0) > 60),
        key=lambda report: number(obj(report.data.get("input")).get("duration_seconds")), default=None,
    )
    primary = max(
        ((report, ratios) for _, matches in groups for report, ratios in matches),
        key=lambda pair: workers(pair[0]), default=None,
    )
    hero = ""
    cohort = "Measured benchmark and compression results"
    if primary is not None:
        report, ratios = primary
        input_info = obj(report.data.get("input"))
        cohort = (f'{fmt(input_info.get("duration_seconds"), 3, " s")} input · '
                  f'{input_info.get("resolution") or "source size unavailable"} · {_label(report)}'
                  f' · {validation_label(report)}')
        strict = report.data.get("validation_mode", "strict") == "strict"
        frames = (obj(report.data.get("validation")).get("validated_video_frames") if strict
                  else obj(report.data.get("output")).get("frame_count"))
        hero = (
            _kpi(fmt(ratios["encode_only"], 2, "×"), "Encode-only speedup")
            + _kpi(fmt(ratios["end_to_end"], 2, "×"), "End-to-end speedup")
            + (_kpi(fmt(frames, 0), "Validated video frames" if strict else "Video frames reported by metadata")
               if number(frames) is not None else "")
        )
    data_notes = "".join(f"<li>{text(note)}</li>" for note in notices)
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        cohort=text(cohort), hero=hero,
        comparisons=_benchmark_section(groups, output), worker_runs=_worker_section(benchmarks, output),
        compression=_compression_section(compression, output), full=_full_section(full, output),
        bottleneck=_bottleneck(full), optimization=_optimization(benchmarks, output),
        scheduling=_schedule(benchmarks, groups),
        validation=_validation(benchmarks, output),
        notices=f'<ul class="notices">{data_notes}</ul>' if data_notes else "",
        inventory=f"{len(benchmarks)} benchmark reports · {len(compression)} compression runs",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="directory containing benchmarks and compression")
    parser.add_argument("--output", type=Path, default=ROOT / "results/dashboard/index.html")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    root = args.results_dir.expanduser().resolve()
    if output.suffix.lower() != ".html" or any(output.is_relative_to(root / name) for name in ("benchmarks", "compression")):
        parser.error("Use an .html output outside the report input directories.")
    benchmarks, compression, notices = load_reports(root)
    page = render_dashboard(benchmarks, compression, notices, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"Dashboard: {output}")
    print(f"Read {len(benchmarks)} benchmark reports and {len(compression)} compression runs.")
    for notice in notices:
        print(f"Note: {notice}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
