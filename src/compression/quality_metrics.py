"""Compare decoded frames with a scaled, unencoded reference."""

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from src.compression.configurations import CompressionConfig
from src.core.segmenter import probe
from src.core.transcoder import TranscodeError, run_ffmpeg, scale_filter
from src.core.video_info import VideoInfo


@dataclass(frozen=True)
class QualityMetrics:
    psnr_db: float | str
    ssim: float
    reference_resolution: str
    compared_frames: int


def _frame_timeline(path: Path) -> tuple[Fraction, list[int]]:
    """Read timestamps in decoded display order for the selected video stream."""
    data = probe(
        path, "-select_streams", "V:0", "-show_frames", "-show_streams",
        "-show_entries", "stream=time_base:frame=best_effort_timestamp",
    )
    try:
        time_base = Fraction(data["streams"][0]["time_base"])
        ticks = [int(frame["best_effort_timestamp"]) for frame in data["frames"]]
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise TranscodeError(f"Missing decoded frame timestamps in {path}.") from exc
    if not ticks or time_base <= 0 or any(a >= b for a, b in zip(ticks, ticks[1:])):
        raise TranscodeError(f"Missing or non-increasing decoded frame timestamps in {path}.")
    return time_base, ticks


def validate_frame_timeline(reference: Path, encoded: Path, *, preserve_start: bool = False) -> int:
    """Verify decoded frame counts and timestamps in display order."""
    return compare_frame_timelines(
        _frame_timeline(reference), _frame_timeline(encoded), preserve_start=preserve_start,
    )


def compare_frame_timelines(reference, encoded, *, preserve_start: bool) -> int:
    ref_base, ref_ticks = reference
    enc_base, enc_ticks = encoded
    if len(ref_ticks) != len(enc_ticks):
        raise TranscodeError("Frame comparison requires identical decoded frame counts.")
    # Standalone quality comparisons can ignore a constant muxer offset.
    ref_start = 0 if preserve_start else ref_ticks[0]
    enc_start = 0 if preserve_start else enc_ticks[0]
    tolerance = max(ref_base, enc_base)
    for index, (ref_tick, enc_tick) in enumerate(zip(ref_ticks, enc_ticks), 1):
        if abs((ref_tick - ref_start) * ref_base - (enc_tick - enc_start) * enc_base) > tolerance:
            raise TranscodeError(f"Frame comparison found a timestamp mismatch at frame {index}.")
    return len(ref_ticks)


def parse_quality_metrics(log: str, resolution: str, expected_frames: int) -> QualityMetrics:
    """Parse overall FFmpeg summaries and verify the per-frame stats counts."""
    number = r"[+-]?(?:\d+(?:\.\d+)?|inf)"
    psnr = re.findall(rf"\[Parsed_psnr_[^\]]*\][^\r\n]*\baverage:({number})\b", log)
    ssim = re.findall(rf"\[Parsed_ssim_[^\]]*\][^\r\n]*\bAll:({number})\b", log)
    if not psnr or not ssim:
        raise TranscodeError("FFmpeg did not produce both PSNR and SSIM summaries.")
    psnr_frames = re.findall(r"(?m)^n:\s*(\d+)[^\r\n]*\bmse_avg:", log)
    ssim_frames = re.findall(r"(?m)^n:\s*(\d+)[^\r\n]*\bAll:", log)
    expected = list(range(1, expected_frames + 1))
    if not expected or any(list(map(int, frames)) != expected for frames in (psnr_frames, ssim_frames)):
        raise TranscodeError("PSNR or SSIM did not compare every expected frame exactly once.")

    psnr_db, ssim_value = float(psnr[-1]), float(ssim[-1])
    if psnr_db < 0 or not math.isfinite(ssim_value) or not -1 <= ssim_value <= 1:
        raise TranscodeError("FFmpeg reported an invalid PSNR or SSIM value.")
    # JSON has no numeric infinity. Exact decoded matches get the string "inf".
    return QualityMetrics("inf" if math.isinf(psnr_db) else psnr_db, ssim_value, resolution, expected_frames)


def quality_args(reference: Path, encoded: Path, settings: CompressionConfig) -> list[str]:
    """Build the two-metric graph, pairing verified frames by display index."""
    scale = scale_filter(settings.width, settings.height, settings.pixel_format)
    index_pts = "settb=1/1000,setpts=N,setsar=1"
    sync = "stats_file=-:shortest=1:repeatlast=0"
    graph = (
        f"[0:V:0]{index_pts},split=2[dist_p][dist_s];"
        f"[1:V:0]{scale},{index_pts},split=2[ref_p][ref_s];"
        f"[dist_p][ref_p]psnr={sync}[psnr];[dist_s][ref_s]ssim={sync}[ssim]"
    )
    threads = str(settings.threads)
    return [
        "-hide_banner", "-loglevel", "info", "-nostats", "-nostdin", "-xerror",
        "-filter_complex_threads", threads, "-threads", threads, "-i", str(encoded),
        "-threads", threads, "-i", str(reference), "-filter_complex", graph,
        "-map", "[psnr]", "-map", "[ssim]", "-fps_mode", "passthrough",
        "-enc_time_base", "filter", "-f", "null", "-",
    ]


def evaluate_quality(
    reference: VideoInfo, encoded: VideoInfo, settings: CompressionConfig,
) -> QualityMetrics:
    """Verify alignment and compare against the in-memory scaled source frames."""
    if (encoded.width != settings.width or encoded.height != settings.height
            or encoded.pixel_format != settings.pixel_format):
        raise TranscodeError("Encoded frames do not match the reference resolution or pixel format.")
    expected = validate_frame_timeline(reference.input_path, encoded.input_path)
    log = run_ffmpeg(*quality_args(reference.input_path, encoded.input_path, settings), include_stderr=True)
    return parse_quality_metrics(log, f"{settings.width}x{settings.height}", expected)
