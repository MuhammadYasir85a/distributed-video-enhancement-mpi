"""Stream evidence for fast checks and a single decoded A/V scan for strict checks."""

from fractions import Fraction
from pathlib import Path

from src.core.merger import (
    AudioTimeline, audio_timelines_from_probe, validate_aac_timelines, validate_copied_audio,
)
from src.core.segmenter import probe
from src.core.transcoder import TranscodeError
from src.core.video_info import VideoInfo


def validate_output_format(output: VideoInfo, width: int, height: int, pixel_format: str) -> None:
    if output.file_size_bytes <= 0 or "mp4" not in (output.container_format or "").split(","):
        raise TranscodeError("Reconstructed output is empty or is not an MP4 container.")
    if (output.width, output.height, output.pixel_format, output.video_codec) != (
        width, height, pixel_format, "h264",
    ):
        raise TranscodeError(
            f"Expected H.264 {width}x{height} {pixel_format}, found "
            f"{output.video_codec} {output.resolution} {output.pixel_format}."
        )


def validate_output_duration(source: VideoInfo, output: VideoInfo) -> None:
    if (not source.duration_seconds or not output.duration_seconds
            or abs(source.duration_seconds - output.duration_seconds) > 0.25):
        raise TranscodeError(
            f"Expected duration within 0.25 s of the source ({source.duration_seconds} s), "
            f"found {output.duration_seconds} s."
        )


def decoded_media(path: Path, threads: int) -> tuple:
    """Decode all frames once and fail even when FFprobe logs an error and exits zero."""
    data = probe(
        path, "-threads", str(threads), "-err_detect", "explode", "-show_streams", "-show_frames",
        "-show_entries", "stream=index,codec_type,codec_name,time_base,channels,sample_rate:"
        "stream_disposition=attached_pic,timed_thumbnails,still_image:"
        "frame=stream_index,best_effort_timestamp,nb_samples",
        fail_on_diagnostics=True,
    )
    try:
        track = next(stream for stream in data.get("streams", []) if stream["codec_type"] == "video"
                     and not any(stream.get("disposition", {}).values()))
        base = Fraction(track["time_base"])
        ticks = [int(frame["best_effort_timestamp"]) for frame in data["frames"]
                 if frame.get("stream_index") == track["index"]]
        if base <= 0 or not ticks:
            raise ValueError("Missing frames or invalid video time base")
        for index, (previous, current) in enumerate(zip(ticks, ticks[1:]), 2):
            if previous >= current:
                raise ValueError(f"Non-increasing video presentation timestamp at frame {index}")
    except (KeyError, ValueError, TypeError, StopIteration, ZeroDivisionError) as exc:
        raise TranscodeError(f"Could not verify decoded video frames from {path}: {exc}.") from exc
    return (base, ticks), audio_timelines_from_probe(data, path)


def validate_decoded_audio(
    source: VideoInfo, output: VideoInfo,
    source_audio: list[AudioTimeline], output_audio: list[AudioTimeline], audio_policy: str,
) -> str:
    if len(source_audio) != source.audio_stream_count or len(output_audio) != source.audio_stream_count:
        raise TranscodeError(
            f"Expected {source.audio_stream_count} decoded audio tracks, "
            f"found {len(source_audio)} in the source and {len(output_audio)} in the output."
        )
    if audio_policy == "aac":
        validate_aac_timelines(source_audio, output_audio)
        return "aac_audio_timing_and_continuity"
    validate_copied_audio(source.input_path, output.input_path)
    return "source_audio_packets_and_timestamps"


def _presentation_bounds(path: Path) -> tuple[Fraction, Fraction, Fraction] | None:
    data = probe(
        path, "-select_streams", "V:0", "-show_packets", "-show_streams",
        "-show_entries", "stream=time_base:packet=pts,flags", fail_on_diagnostics=True,
    )
    try:
        base = Fraction(data["streams"][0]["time_base"])
        packets = [row for row in data.get("packets", []) if "D" not in row.get("flags", "")]
        if not packets or any("pts" not in row for row in packets) or base <= 0:
            return None
        ticks = [int(row["pts"]) for row in packets]
        return base, min(ticks) * base, max(ticks) * base
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _audio_properties(path: Path) -> list[tuple]:
    data = probe(
        path, "-select_streams", "a", "-show_streams",
        "-show_entries", "stream=codec_name,sample_rate,channels", fail_on_diagnostics=True,
    )
    return [(row.get("codec_name"), row.get("sample_rate"), row.get("channels"))
            for row in data.get("streams", [])]


def validate_fast(source: VideoInfo, output: VideoInfo, audio_policy: str, encoded_count: int) -> dict:
    """Check available packet/metadata evidence without claiming decoded verification."""
    original, reconstructed = _audio_properties(source.input_path), _audio_properties(output.input_path)
    expected_audio = [("aac", rate, channels) for _, rate, channels in original] if audio_policy == "aac" else original
    if reconstructed != expected_audio or len(reconstructed) != source.audio_stream_count:
        raise TranscodeError("Reconstructed audio stream properties do not match the expected policy.")
    if output.frame_count is not None and output.frame_count != encoded_count:
        raise TranscodeError("Reported output frame count differs from the encoded packet count.")
    if source.frame_count is not None and source.frame_count != encoded_count:
        raise TranscodeError("Known source frame count differs from the encoded packet count.")
    before, after = _presentation_bounds(source.input_path), _presentation_bounds(output.input_path)
    if before is not None and after is not None:
        tolerance = max(before[0], after[0])
        if any(abs(start - finish) > tolerance for start, finish in zip(before[1:], after[1:])):
            raise TranscodeError("Reconstructed packet presentation bounds differ from the source.")
    return {
        "audio_stream_properties": "passed",
        "packet_timestamp_bounds": "passed" if before is not None and after is not None else "unavailable",
        "frame_count_evidence": {
            "source_reported_frames": source.frame_count, "output_reported_frames": output.frame_count,
            "encoded_video_packets": encoded_count,
        },
        "decoded_frame_timeline": "not_run", "full_output_decode": "not_run",
        "validated_video_frames": None,
    }
