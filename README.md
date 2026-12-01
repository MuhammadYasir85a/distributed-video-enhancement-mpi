# Distributed Video Processing Using MPI with Comparative Scheduling Analysis

Video transcoding can be CPU-intensive. Splitting a video into smaller jobs lets multiple processes work in parallel, but differences in segment processing times can leave workers idle. This PDC project measures how scheduling affects end-to-end performance and worker utilization under controlled video workloads and worker configurations.

## Current status

Phase 1 provides a local environment check, an FFprobe-backed metadata inspection module, a CLI with text and JSON output, and deterministic parser tests. The sequential transcoding baseline, segmentation, merging, MPI execution, scheduling, and benchmarking are planned in later phases.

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

## Test

```sh
python -m pytest -q
```

The unit tests mock FFprobe and use tiny temporary input files, so they can run without a downloaded video or FFmpeg.
