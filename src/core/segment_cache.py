"""Opt-in, content-keyed cache for immutable packet-copy segments."""

import json
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from src.core.segmenter import Segment, split_video
from src.core.video_info import file_sha256


def _load(entry: Path, specification: dict) -> list[Segment]:
    manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input"] != specification:
        raise ValueError("Segment cache metadata mismatch")
    segments = []
    for index, row in enumerate(manifest["segments"]):
        path = entry / f'segment-{index:06d}{specification["container_suffix"]}'
        duration = Fraction(row["duration"])
        if (duration <= 0 or path.is_symlink() or not path.is_file()
                or path.stat().st_size != row["size"] or file_sha256(path) != row["sha256"]):
            raise ValueError(f"Invalid cached segment {index}")
        segments.append(Segment(index, path, duration))
    if not segments:
        raise ValueError("Empty segment cache")
    return segments


def prepare_segments(
    source: Path, work: Path, target_seconds: int, threads: int, *,
    source_sha256: str, ffmpeg_version: str, track: dict, cache_dir: Path | None,
) -> tuple[list[Segment], dict]:
    """Never reuse entries with changed input, split settings, or segment bytes."""
    def split(directory):
        return split_video(source, directory, target_seconds, threads, verify_decode=False, track=track)

    if cache_dir is None:
        return split(work), {"status": "disabled"}
    specification = {
        "algorithm": "keyframe-packet-copy-v1", "source_sha256": source_sha256,
        "target_seconds": target_seconds, "container_suffix": source.suffix.lower(),
        "ffmpeg_version": ffmpeg_version,
        "video_track": {key: track.get(key) for key in (
            "index", "codec_name", "profile", "width", "height", "pix_fmt",
            "time_base", "start_pts", "r_frame_rate", "extradata_size",
        )},
    }
    key = sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    entry = cache_dir / key

    if entry.exists() or entry.is_symlink():
        try:
            if entry.is_symlink():
                raise ValueError("Unexpected cache symlink")
            return _load(entry, specification), {"status": "hit", "key": key}
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            # Preserve the damaged entry for inspection and rebuild in job staging.
            return split(work), {"status": "invalid", "key": key}

    with TemporaryDirectory(prefix=".building-", dir=cache_dir) as temp:
        staged = Path(temp) / "entry"
        staged.mkdir()
        segments = split(staged)
        manifest = {
            "input": specification,
            "segments": [
                {"duration": str(segment.duration), "size": segment.path.stat().st_size,
                 "sha256": file_sha256(segment.path)}
                for segment in segments
            ],
        }
        (staged / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        try:
            staged.rename(entry)
        except OSError:
            if not entry.is_dir():
                raise
            # Another process published first. Validate its immutable result.
            try:
                return _load(entry, specification), {"status": "miss", "key": key}
            except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
                return split(work), {"status": "invalid", "key": key}
    return [replace(item, path=entry / item.path.name) for item in segments], {"status": "miss", "key": key}
