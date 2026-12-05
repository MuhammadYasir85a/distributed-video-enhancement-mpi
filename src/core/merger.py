"""Rejoin ordered video segments and retain the source audio timeline."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from src.core.segmenter import Segment, probe, video_track
from src.core.transcoder import TranscodeError, run_ffmpeg, verify_decodable


@dataclass(frozen=True)
class AudioTimeline:
    codec: str
    channels: int
    sample_rate: int
    start: Fraction
    end: Fraction
    samples: int
    largest_discontinuity: Fraction


def _packet_tracks(path: Path, *, audio_only: bool = False) -> list[tuple[Fraction, list[dict]]]:
    selection = ("-select_streams", "a") if audio_only else ()
    data = probe(
        path, *selection, "-show_packets", "-show_streams", "-show_data_hash", "sha256",
        "-show_entries",
        "stream=index,codec_type,time_base,codec_name,disposition:"
        "stream_disposition=attached_pic:packet=stream_index,pts,dts,duration,data_hash",
    )
    streams = data.get("streams", [])
    selected = [stream for stream in streams if stream["codec_type"] == "audio"]
    if not audio_only:
        video = next(
            (stream for stream in streams if stream["codec_type"] == "video"
             and not stream.get("disposition", {}).get("attached_pic")),
            None,
        )
        if video is None:
            raise TranscodeError(f"No video stream to validate: {path}")
        selected.insert(0, video)
    packets = {stream["index"]: [] for stream in selected}
    for packet in data.get("packets", []):
        if packet["stream_index"] in packets:
            packets[packet["stream_index"]].append(packet)
    return [(Fraction(stream["time_base"]), packets[stream["index"]]) for stream in selected]


def _validate_packet_tracks(before, after) -> None:
    if len(before) != len(after):
        raise TranscodeError("Reconstruction changed the number of video or audio tracks.")
    for track, ((source_base, source_packets), (output_base, output_packets)) in enumerate(
        zip(before, after)
    ):
        if len(source_packets) != len(output_packets):
            raise TranscodeError(f"Reconstruction changed the packet count on track {track}.")
        for index, (original, reconstructed) in enumerate(zip(source_packets, output_packets)):
            if not original.get("data_hash") or original["data_hash"] != reconstructed.get("data_hash"):
                raise TranscodeError(f"Reconstruction changed track {track}, packet {index}.")
            for field in ("pts", "dts", "duration"):
                first, second = original.get(field), reconstructed.get(field)
                if first is None and second is None:
                    continue
                if (first is None or second is None
                        or abs(first * source_base - second * output_base) > max(source_base, output_base)):
                    raise TranscodeError(
                        f"Reconstruction changed {field} on track {track}, packet {index}."
                    )


def validate_reconstruction(source: Path, output: Path, threads: int) -> None:
    """Require unchanged packet content, ordering and timestamps to within one tick."""
    _validate_packet_tracks(_packet_tracks(source), _packet_tracks(output))
    verify_decodable(output, threads)


def validate_copied_audio(source: Path, output: Path) -> None:
    """Compare all original audio packets and timestamps after remuxing."""
    _validate_packet_tracks(
        _packet_tracks(source, audio_only=True), _packet_tracks(output, audio_only=True),
    )


def _audio_timelines(path: Path) -> list[AudioTimeline]:
    data = probe(
        path, "-select_streams", "a", "-show_frames", "-show_streams", "-show_entries",
        "stream=index,codec_type,codec_name,time_base,channels,sample_rate:"
        "frame=stream_index,best_effort_timestamp,nb_samples",
    )
    return audio_timelines_from_probe(data, path)


def audio_timelines_from_probe(data: dict, path: Path) -> list[AudioTimeline]:
    audio = [stream for stream in data.get("streams", []) if stream.get("codec_type") == "audio"]
    indices = {stream["index"] for stream in audio}
    frames_by_stream = {}
    for frame in data.get("frames", []):
        if frame.get("stream_index") in indices:
            frames_by_stream.setdefault(frame["stream_index"], []).append(frame)

    timelines = []
    for stream in audio:
        try:
            time_base = Fraction(stream["time_base"])
            rate = int(stream["sample_rate"])
            channels = int(stream["channels"])
            codec = stream["codec_name"]
            frames = frames_by_stream[stream["index"]]
            starts = [int(frame["best_effort_timestamp"]) * time_base for frame in frames]
            counts = [int(frame["nb_samples"]) for frame in frames]
            if time_base <= 0 or rate <= 0 or channels <= 0 or not all(count > 0 for count in counts):
                raise ValueError("Invalid decoded audio frame or stream")
            ends = [start + Fraction(count, rate) for start, count in zip(starts, counts)]
            discontinuity = max(
                (abs(start - previous) for start, previous in zip(starts[1:], ends)),
                default=Fraction(),
            )
            timelines.append(AudioTimeline(
                codec, channels, rate, starts[0], ends[-1], sum(counts), discontinuity,
            ))
        except (KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
            raise TranscodeError(f"Could not read decoded audio timing from {path}.") from exc
    return timelines


def validate_aac_audio(source: Path, output: Path) -> None:
    """Validate decoded AAC timing, allowing codec delay and tail padding."""
    validate_aac_timelines(_audio_timelines(source), _audio_timelines(output))


def validate_aac_timelines(before: list[AudioTimeline], after: list[AudioTimeline]) -> None:
    if len(before) != len(after):
        raise TranscodeError("Reconstruction changed the number of audio tracks.")
    padding_tolerance = Fraction(1, 20)  # 50 ms for codec delay and tail padding.
    for index, (original, converted) in enumerate(zip(before, after)):
        if (converted.codec != "aac" or converted.channels != original.channels
                or converted.sample_rate != original.sample_rate):
            raise TranscodeError(f"AAC track {index} has an unexpected codec, channel count or sample rate.")
        sample_drift = Fraction(abs(converted.samples - original.samples), original.sample_rate)
        if max(abs(converted.start - original.start), abs(converted.end - original.end),
               sample_drift) > padding_tolerance:
            raise TranscodeError(f"AAC track {index} has a start, end or sample-count mismatch.")
        if converted.largest_discontinuity > Fraction(2, 1000):
            raise TranscodeError(f"AAC track {index} has a gap or overlap over 2 ms.")


def concatenate_segments(
    source: Path, segments: list[Segment], destination: Path, *,
    audio_policy: str = "copy", threads: int = 2, source_track: dict | None = None,
) -> None:
    """Write ordered video and one continuous audio encode or copy to staging."""
    if audio_policy == "copy":
        audio_args = ["-c:a", "copy"]
    elif audio_policy == "aac":
        audio_args = ["-c:a", "aac", "-b:a", "128k", "-threads:a", str(threads)]
    else:
        raise ValueError(f"Unknown reconstruction audio policy: {audio_policy}")
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise TranscodeError(f"Output already exists: {destination}")
    ordered = sorted(segments, key=lambda segment: segment.index)
    directory = ordered[0].path.parent if ordered else None
    if not ordered or any(
        segment.index != index or segment.path.parent != directory
        or segment.path.name != f"segment-{index:06d}.mp4" or not segment.path.is_file()
        or segment.duration <= 0
        for index, segment in enumerate(ordered)
    ):
        raise TranscodeError("Segments must be complete, contiguous, and in the same directory.")

    track = source_track if source_track is not None else video_track(source)
    time_base = Fraction(track["time_base"])
    start = int(track.get("start_pts", 0)) * time_base
    # Round cumulative offsets so microsecond rounding does not accumulate.
    cumulative = Fraction()
    lines = ["ffconcat version 1.0"]
    for segment in ordered:
        before = round(cumulative * 1_000_000)
        cumulative += segment.duration
        micros = round(cumulative * 1_000_000) - before
        lines.extend((
            f"file {segment.path.name}",
            f"duration {micros // 1_000_000}.{micros % 1_000_000:06d}",
        ))
    with NamedTemporaryFile(
        mode="w", encoding="ascii", suffix=".ffconcat", dir=directory,
    ) as file:
        file.write("\n".join(lines) + "\n")
        file.flush()
        run_ffmpeg(
            "-v", "error", "-nostdin", "-xerror", "-n", "-copyts",
            "-itsoffset", f"{float(start):.6f}", "-f", "concat", "-safe", "1",
            "-auto_convert", "0", "-i", file.name, "-i", str(source.absolute()),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", *audio_args, "-map_chapters", "-1",
            "-avoid_negative_ts", "disabled", "-video_track_timescale", str(time_base.denominator),
            "-movie_timescale", "1000000", "-f", "mp4", str(destination),
        )


def merge_segments(source: Path, segments: list[Segment], destination: Path, threads: int) -> None:
    """Publish a Phase 3 round trip only when its video and audio packets match."""
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise TranscodeError(f"Output already exists: {destination}")
    with TemporaryDirectory(prefix=".merge-", dir=destination.parent) as work:
        staged = Path(work) / "reconstructed.mp4"
        concatenate_segments(source, segments, staged)
        validate_reconstruction(source, staged, threads)
        destination.hardlink_to(staged)
