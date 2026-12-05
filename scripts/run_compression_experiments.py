"""Run one named H.264 experiment or explicitly select the complete matrix."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compression.configurations import CONFIGURATIONS
from src.compression.experiments import run_experiments
from src.compression.reports import write_reports
from src.core.transcoder import TranscodeError
from src.core.video_info import VideoInspectionError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="local source video")
    parser.add_argument("--output-dir", type=Path, default=Path("output/compression"))
    parser.add_argument("--duration", type=float, help="make a shared clip from the start, in seconds")
    parser.add_argument("--quality", action="store_true", help="measure PSNR and SSIM")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--experiment", choices=CONFIGURATIONS, help="run one configuration")
    selection.add_argument("--all", action="store_true", help="explicitly run all five configurations")
    args = parser.parse_args()
    ids = list(CONFIGURATIONS) if args.all else [args.experiment]

    scope = "the full input" if args.duration is None else f"a {args.duration:g}-second clip"
    print(f"Running {', '.join(ids)} on {scope}...", flush=True)
    try:
        report = run_experiments(
            args.input, args.output_dir, ids, duration=args.duration, quality=args.quality,
        )
        json_path, csv_path = write_reports(report, Path("results/compression"))
    except (OSError, ValueError, TranscodeError, VideoInspectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted by the user.", file=sys.stderr)
        return 130

    for row in report["experiments"]:
        print(f"{row['experiment_id']}: {row['status']}")
        if row["error"]:
            print(f"  {row['error']}", file=sys.stderr)
    print(f"Videos: {report['output_directory']}")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    if any(row["status"] == "interrupted" for row in report["experiments"]):
        return 130
    return int(any(row["status"] != "success" for row in report["experiments"]))


if __name__ == "__main__":
    raise SystemExit(main())
