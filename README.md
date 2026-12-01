# Distributed Video Processing Using MPI with Comparative Scheduling Analysis

Video transcoding can be CPU-intensive. Splitting a video into smaller jobs lets multiple processes work in parallel, but differences in segment processing times can leave workers idle. This PDC project measures how scheduling affects end-to-end performance and worker utilization under controlled video workloads and worker configurations.

## Current status

Phase 1 provides environment checks and FFprobe-backed video inspection. Phase 2 adds a whole-video sequential transcoding baseline with output validation and a JSON timing report. Phase 3 adds keyframe-based segmentation and ordered reconstruction checks. MPI execution, scheduling, and automated benchmarking are planned in later phases.

## Planned architecture

Video inspection feeds a segmenter. An MPI coordinator assigns segments to workers through an interchangeable scheduling policy. Each worker runs FFmpeg with the same encoding settings. The coordinator collects completed segments for ordered reconstruction, validation, and performance reporting. Initial experiments will run on one multicore machine.

The four policies are static block, block-cyclic, dynamic task, and guided dynamic scheduling. The goal is to measure how their performance changes across workloads, using the same inputs and encoding settings for each policy in a comparison.

The technology stack is Python, FFmpeg and FFprobe, Open MPI and mpi4py for later phases, and pytest for testing. See [Architecture](docs/architecture.md) and the [development plan](docs/development_plan.md).

## Fedora setup

Run from the repository root. On a system without FFmpeg and FFprobe, Fedora's [ffmpeg-free package](https://packages.fedoraproject.org/pkgs/ffmpeg/ffmpeg-free/) provides both commands. Keep an existing working FFmpeg installation if it already provides both.

```sh
sudo dnf install python3 python3-pip
sudo dnf install ffmpeg-free
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

The inspection code uses Python 3.10+ and the FFprobe JSON interface. Phase 1 was verified with Python 3.14.10, FFmpeg/FFprobe 8.1.3, and pytest 8.4.2. The checker also reports Open MPI and mpi4py when available. On Fedora x86-64, the optional [Open MPI package](https://packages.fedoraproject.org/pkgs/openmpi/openmpi/) can be enabled for the current shell with these commands.

```sh
sudo dnf install openmpi
source /etc/profile.d/modules.sh
module load mpi/openmpi-x86_64
python scripts/check_environment.py
```

The checker looks for the `libx264` encoder in FFmpeg's encoder list. Encoder availability varies by build. Video inspection only reads metadata, so Phase 1 works without `libx264`. The checker returns status 1 if either FFmpeg or FFprobe cannot report its version.

## Inspect a video

Place the downloaded video at `data/input/benchmark.mp4`, or substitute its actual path.

```sh
python scripts/inspect_video.py "data/input/benchmark.mp4"
python scripts/inspect_video.py --json "data/input/benchmark.mp4"
```

JSON reports the absolute input path and exact frame rates as strings, such as `"30000/1001"`. Unavailable fields are `null`, including frame count when FFprobe supplies no usable `nb_frames` value. MB uses 1,000,000 bytes. Width, height, and video metadata refer to the first non-cover video stream. Audio details refer to the first audio stream, and the stream count includes all audio streams. The CLI sends inspection errors to stderr and returns status 1. Argument errors return status 2.

## Run the sequential baseline

Use an FFmpeg build with `libx264` support. The environment check reports whether this encoder is available.

```sh
python -m src.sequential data/input/benchmark.mp4 output/benchmark-720p.mp4 \
    --height 720 --preset veryfast --crf 23 --threads 2 \
    --report output/benchmark-720p.json
```

These are the default encoding settings. The transcoder scales to the selected even height and derives an even width while preserving display aspect ratio. It preserves video frame timing, encodes H.264 with `yuv420p`, and converts all audio streams to AAC at 128 kbps per stream. Thread settings apply per FFmpeg stage or stream, so one sequential process can use multiple CPU threads. Output and report paths must be new files.

The CLI checks output metadata and decodes the full output before publishing it. The JSON report includes the settings, input and output metadata, FFmpeg version, transcoding wall time, and end-to-end wall time. End-to-end time includes input inspection, setup, encoding, validation, and output publication. Tool version discovery and JSON reporting are outside the timed interval. Use this whole-video result to establish baseline behavior. The later scheduling comparison will use equivalent sequential and MPI segment workloads.

## Verify segmentation and reconstruction

```sh
python -m src.segmented data/input/benchmark.mp4 output/benchmark-reconstructed.mp4 \
    --segment-seconds 60 --threads 2
```

This round trip takes a local MP4 with H.264 video. It copies the first non-cover video track into independently decodable segments at existing keyframes. Segment length is a target. The actual boundary depends on the source keyframes. It joins the video segments in order and copies all original audio tracks with their timestamps. The command prints segment durations and deletes the temporary segments after the run.

Before publishing the reconstructed MP4, the program compares packet counts, payloads, and timestamps for the selected video and every audio track, then checks that FFmpeg can decode the entire result. Inputs whose keyframe structure or timing prevents faithful reconstruction produce an error. This round trip validates the split and merge; Phase 2 remains the whole-video encoding run.

## Test

```sh
python -m pytest -q
```

The metadata unit tests mock FFprobe. The sequential integration tests generate a small clip and skip when FFmpeg, FFprobe, or `libx264` is unavailable.
