"""Run the Phase 3 keyframe split and ordered reconstruction check."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.core.merger import merge_segments
from src.core.segmenter import split_video
from src.core.transcoder import TranscodeError


def run_round_trip(source: Path, output: Path, target_seconds: int, threads: int) -> dict:
    source = source.expanduser().resolve()
    output = output.expanduser().absolute()
    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise TranscodeError(f"Expected an existing MP4 input: {source}")
    if output.suffix.lower() != ".mp4" or output.exists() or output.is_symlink():
        raise TranscodeError(f"Expected a new MP4 output path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".segments-", dir=output.parent) as work:
        directory = Path(work)
        segments = split_video(source, directory, target_seconds, threads)
        merge_segments(source, segments, output, threads)
    return {
        "input": str(source),
        "output": str(output),
        "target_segment_seconds": target_seconds,
        "segment_count": len(segments),
        "segments": [
            {"index": segment.index, "duration_seconds": float(segment.duration)}
            for segment in segments
        ],
        "validation": "segment decoding, packet content and timing, and full output decode passed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--segment-seconds", type=int, default=60)
    parser.add_argument("--threads", type=int, default=2, help="FFmpeg decoding threads")
    args = parser.parse_args()
    if min(args.segment_seconds, args.threads) < 1:
        parser.error("Segment seconds and threads must be positive.")
    try:
        summary = run_round_trip(args.input, args.output, args.segment_seconds, args.threads)
    except (OSError, TranscodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
