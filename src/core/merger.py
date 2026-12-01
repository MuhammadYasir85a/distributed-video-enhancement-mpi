"""Rejoin ordered video segments and retain the source audio timeline."""

from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from src.core.segmenter import Segment, probe, video_track
from src.core.transcoder import TranscodeError, run_ffmpeg, verify_decodable


def _packet_tracks(path: Path) -> list[tuple[Fraction, list[dict]]]:
    data = probe(
        path, "-show_packets", "-show_streams", "-show_data_hash", "sha256",
        "-show_entries",
        "stream=index,codec_type,time_base,codec_name,disposition:"
        "stream_disposition=attached_pic:packet=stream_index,pts,dts,duration,data_hash",
    )
    streams = data.get("streams", [])
    video = next(
        (stream for stream in streams if stream["codec_type"] == "video"
         and not stream.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise TranscodeError(f"No video stream to validate: {path}")
    selected = [video, *(stream for stream in streams if stream["codec_type"] == "audio")]
    packets = {stream["index"]: [] for stream in selected}
    for packet in data.get("packets", []):
        if packet["stream_index"] in packets:
            packets[packet["stream_index"]].append(packet)
    return [(Fraction(stream["time_base"]), packets[stream["index"]]) for stream in selected]


def validate_reconstruction(source: Path, output: Path, threads: int) -> None:
    """Require unchanged packet content, ordering and timestamps to within one tick."""
    before, after = _packet_tracks(source), _packet_tracks(output)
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
    verify_decodable(output, threads)


def merge_segments(source: Path, segments: list[Segment], destination: Path, threads: int) -> None:
    """Stream-copy video segments in index order, then remux the untouched source audio."""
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

    track = video_track(source)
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
    ) as file, TemporaryDirectory(prefix=".merge-", dir=destination.parent) as work:
        file.write("\n".join(lines) + "\n")
        file.flush()
        staged = Path(work) / "reconstructed.mp4"
        run_ffmpeg(
            "-v", "error", "-nostdin", "-xerror", "-n", "-copyts",
            "-itsoffset", f"{float(start):.6f}", "-f", "concat", "-safe", "1",
            "-auto_convert", "0", "-i", file.name, "-i", str(source.absolute()),
            "-map", "0:v:0", "-map", "1:a?", "-c", "copy", "-map_chapters", "-1",
            "-avoid_negative_ts", "disabled", "-video_track_timescale", str(time_base.denominator),
            "-movie_timescale", "1000000", "-f", "mp4", str(staged),
        )
        validate_reconstruction(source, staged, threads)
        destination.hardlink_to(staged)
