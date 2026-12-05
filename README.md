# Quality-Aware Parallel Video Compression and Transcoding Using MPI

Video transcoding can be CPU-intensive. Splitting a video into smaller jobs lets multiple processes work in parallel, but differences in segment processing times can leave workers idle. This PDC project measures how scheduling affects end-to-end performance and worker utilization under controlled video workloads and worker configurations.

## Current status

Phase 1 provides environment checks and FFprobe-backed video inspection. Phase 2 adds whole-video sequential transcoding. Phase 3 adds keyframe-based segmentation and ordered reconstruction checks. Phase 4A adds controlled H.264 compression experiments. Phase 4B adds a sequential segmented baseline. Phase 4C extends that baseline to the 4K VP9/Opus reference in Matroska. Phase 5A adds single-machine MPI segment encoding with contiguous static assignments.

## Planned architecture

Video inspection feeds a segmenter. An MPI coordinator assigns segments to workers through an interchangeable scheduling policy. Each worker runs FFmpeg with the same encoding settings. The coordinator collects completed segments for ordered reconstruction, validation, and performance reporting. Initial experiments will run on one multicore machine.

The four policies are static block, block-cyclic, dynamic task, and Guided Self-Scheduling (GSS). The goal is to measure how their performance changes across workloads, using the same inputs and encoding settings for each policy in a comparison.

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

## Run a short compression experiment

```sh
python scripts/run_compression_experiments.py data/input/benchmark.mp4 \
    --experiment B --duration 30 --quality
```

The command uses one 30-second excerpt and writes the validated MP4 under `output/compression/` and JSON/CSV reports under `results/compression/`. See the [Phase 4A walkthrough](docs/compression_experiments.md) for the A–E settings, quality reference, and CPU inspection commands.

## Run the sequential segmented baseline

In the VS Code terminal, prepare a short clip from the existing Big Buck Bunny benchmark. The source stays intact.

```bash
ffmpeg -hide_banner -loglevel error -n -i data/input/benchmark.mp4 -t 30 \
  -map 0:V:0 -map '0:a?' -c copy output/phase4b-input-30s.mp4
python3 -m src.sequential_segmented output/phase4b-input-30s.mp4 \
  output/phase4b-sequential-30s.mp4 --segment-seconds 5 --quality \
  --report results/benchmarks/phase4b-sequential-30s.json
```

This command uses configuration B for video (1280×720 H.264, `veryfast`, CRF 23, two FFmpeg threads) and stream-copies the original audio once after joining the encoded segments. The JSON gives stage timings and validation results. The matching `.segments.csv` lists each segment's index, start relative to the first video frame, source duration, size, and encode time. A split interval is a target because cuts occur on existing keyframes. Once the short run passes, use `data/input/benchmark.mp4` and fresh destinations for a full run, with a larger target such as 60 seconds.

For H.264 in MP4, the pipeline checks copied audio packet contents and timing. Both input paths check segment compatibility, encoded packet order, decoded frame count and presentation timestamps, and full output decoding. For a visual check, play the output around the joins listed in the segment CSV. Use the same input, segment target, encoding parameters, and validation in later MPI runs.

### Run a short 4K reference check

Prepare a stream-copy sample beginning at the verified initial keyframe in `data/input/reference.mkv`. Keeping the sample in Matroska preserves its VP9 video and Opus audio. Video and audio packet boundaries can give slightly different endpoints, so inspect the actual sample and use this same file in each comparison.

```bash
ffmpeg -hide_banner -loglevel error -n -i data/input/reference.mkv -t 30 \
  -map 0:V:0 -map '0:a?' -c copy data/samples/reference-4k-30s.mkv
ffprobe -v error -show_format -show_streams -of json data/samples/reference-4k-30s.mkv
sha256sum data/samples/reference-4k-30s.mkv
python3 -m src.sequential_segmented data/samples/reference-4k-30s.mkv \
  output/phase4c-reference-720p.mp4 --segment-seconds 5 --quality \
  --report results/benchmarks/phase4c-reference-30s.json
```

For this known 60 fps source, the first 1,800 decoded video frames span approximately 30 seconds. Verify the actual output against the sample rather than assuming the clip contains exactly that count. If a fixed video frame count is required for a comparison, use the same starting keyframe and `-frames:v 1800` in place of `-t 30` for a new sample, then verify its audio and video endpoints.

The segmented encoder preserves source presentation timing and frame count. A 60 fps source stays at approximately 60 fps in the output, with rational rate differences possible from container timestamp rounding. The VP9/Matroska path encodes the source audio once to AAC at 128 kbps per stream and checks its decoded timing and continuity. The JSON reports input/output file compression ratio and percent size change, and the per-segment CSV records actual segment lengths and encode times. Keep the 4K report separate from the Big Buck Bunny report.

`--quality` compares against the original sample decoded and scaled directly to 720p. PSNR and SSIM measure compression at that resolution. They do not measure 4K detail lost in scaling. Quality runtime is tracked separately from the baseline time.

## Demonstrate MPI on the 30-second sample

Run from the repository root in the VS Code integrated terminal. Load Fedora's Open MPI module before installing or importing `mpi4py`. Use your usual virtual environment if you already have one. [mpi4py installation documentation](https://mpi4py.github.io/mpi4py/stable/html/install.html)

```bash
source /etc/profile.d/modules.sh
module load mpi/openmpi-x86_64
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt mpi4py
python3 -c 'from mpi4py import MPI; print(MPI.Get_library_version())'
python3 -m pytest -q tests/test_mpi_transcode.py
python3 -m pytest -q
```

The focused test suite includes a tiny generated-video test that launches three ranks through Open MPI. If `mpirun` or `mpi4py` is unavailable, pytest skips that integration test. Check that it ran before the demo.

Use the existing 30-second sample in every run. Generate a fresh sequential report with an input SHA-256 so the MPI CLI can verify that the speedup comparison uses the same file, settings, segment cuts, and validation. This demo leaves optional quality scoring off in all three runs.

```bash
python3 -m src.sequential_segmented data/samples/reference-4k-30s.mkv \
  output/phase5a-sequential.mp4 --segment-seconds 5 \
  --report results/benchmarks/phase5a-sequential.json

mpirun --bind-to none -np 2 python3 -m src.mpi_transcode \
  data/samples/reference-4k-30s.mkv output/phase5a-mpi-1w.mp4 \
  --segment-seconds 5 --report results/benchmarks/phase5a-mpi-1w.json \
  --sequential-report results/benchmarks/phase5a-sequential.json

mpirun --bind-to none -np 3 python3 -m src.mpi_transcode \
  data/samples/reference-4k-30s.mkv output/phase5a-mpi-2w.mp4 \
  --segment-seconds 5 --report results/benchmarks/phase5a-mpi-2w.json \
  --sequential-report results/benchmarks/phase5a-sequential.json
```

`-np 2` gives one worker plus rank 0. `-np 3` gives two workers plus rank 0. Keep the FFmpeg setting of two threads per worker. `--bind-to none` lets the local operating system place the ranks and their threads. After these runs pass, an optional four-worker run uses `-np 5` and fresh `phase5a-mpi-4w` output and report names. [Open MPI launch options](https://docs.open-mpi.org/en/v5.0.x/man-openmpi/man1/mpirun.1.html)

In the two-worker demo, look for both ranks starting their first segment before either completes it. The report records worker PIDs and encode intervals on the same local monotonic clock. Check `mpi.concurrent_encoding_observed`, `validation`, and the `.segments.csv` assignment rows. The coordinator reports parallel encoding wall time separately from the sum of worker encode times.

The internal end-to-end benchmark uses the same setup-through-validation boundary as the sequential run. MPI launcher startup, shutdown, optional quality evaluation, and report writing are outside that boundary. Use the same timing scope for both sides of each speedup comparison. Output and report names must be new for each run.

## Open the performance dashboard

```bash
python3 scripts/generate_dashboard.py
xdg-open results/dashboard/index.html
```

The standalone HTML embeds the measured results and needs no server or internet connection. The generator reads the report directories and overwrites only its own HTML output. To check the data and calculations without transcoding media, run `python3 -m pytest -q tests/test_dashboard.py`.

For a demo, start with the same-input sequential and MPI timing charts, then open Worker activity to show the overlapping rank intervals. The compression section shows the size and quality tradeoff for the Big Buck Bunny test. Use the separate full 4K baseline to explain the split and validation bottleneck, and finish with the scheduling evidence and validation table. The dashboard marks policies without reports as **Not measured**.

## Compare schedulers and validate the full reference

`src.mpi_transcode` accepts `--scheduler static` (the default), `--scheduler block-cyclic`, `--scheduler dynamic`, and `--scheduler guided`. Guided uses consecutive chunks of size `max(1, ceil(remaining_unassigned_segments / worker_count))`, recalculated at every dispatch. The worker count in the formula excludes rank 0. Workers encode their chunks sequentially and request the next chunk by returning the completed one. The JSON records the chunks in dispatch order and the segment CSV includes the chunk ID.

The two segmented CLIs both default to `--validation strict`. Strict checks each output packet, decodes source and output audio/video once each, and verifies decoded frame count, timestamps, and audio continuity. `--validation fast` checks the encoded packet sequence, stream properties, duration, and available count and timestamp evidence. Its reports explicitly show that full decoding and decoded audio continuity checks were skipped.

The experimental `--scheduler lpt` sorts by a cost estimate from the source segment duration and byte size before dispatching one task at a time. `--scheduler adaptive` starts with the same costs, learns each rank's cost per elapsed second from completed segments, and can defer a task when an active rank is predicted to finish it sooner. The MPI report records prediction overhead and per-assignment estimates. The diagnostic script's oracle uses recorded sequential times and reports a theoretical replay separately from measured runs.

Run the short sample matrix in the VS Code terminal with the Open MPI module loaded. Use fresh labels:

```bash
python3 scripts/run_scheduler_sweep.py --label short-fast-01 \
  --segment-seconds 1 --validation fast --workers 1 2 4 6 8 \
  --schedulers static block-cyclic dynamic guided
python3 scripts/generate_dashboard.py
```

The sweep runs a matching sequential baseline for each segment-duration and FFmpeg-thread setting, followed by the requested MPI runs one at a time. It saves CPU topology and resource logs under `output/scheduler-sweeps/<label>/`. MPI ranks can run on any available logical CPU. The 30-second clip has at most seven usable segment starts, so an eight-worker run leaves at least one worker idle. Segment lengths and encode demands differ even when worker assignments have equal counts.

To tune Dynamic scheduling on the 30-second clip, start with a fresh label. This matrix runs six sequential controls and 18 MPI runs:

```bash
python3 scripts/run_scheduler_sweep.py data/samples/reference-4k-30s.mkv \
  --label dynamic-tune-01 --segment-seconds 2 5 10 --threads 1 2 \
  --workers 4 6 8 --schedulers dynamic --validation fast
```

For a shorter pilot, use `--segment-seconds 2 --workers 4` with both thread settings. The segmented CLIs also accept a single `--threads` value and default to 2. FFmpeg applies this setting to selected decoding, filtering, and encoding operations. Other runtime components may use additional CPU resources.

Open `results/benchmarks/<label>/summary.csv` to compare actual segment counts, active worker counts, encoding and end-to-end wall times, and speedup and efficiency against the matched control. The encoding time required for 80% efficiency is recalculated for each control as its encoding wall time divided by `0.8 × workers`. Compare raw times as well as efficiency when changing the sequential control. All worker counts exclude the coordinator and efficiency uses the number of launched workers.

Worker entries in each MPI JSON record the assigned segments, busy time and idle time within the encoding phase. Idle time includes all time outside the worker's segment encodes. The summary also includes GNU time's whole-command CPU percentage when available. For example, 300% represents around three logical CPUs' worth of accounted CPU time on average during that command.

After reviewing short-run results, select a scheduler and worker count for the full reference. This example shows the command shape for one candidate. `--allow-full` explicitly authorizes the long run:

```bash
python3 scripts/run_scheduler_sweep.py data/input/reference.mkv \
  --label full-fast-01 --allow-full --segment-seconds 30 \
  --validation fast --schedulers dynamic --workers 6
```

Use a separate label and `--validation strict` for a research-grade full run. Compare only reports with the same validation mode, input hash, settings, segment boundaries, timing version, and cache state. The 1,200-second target requires a real full-video report in its selected validation mode.

Both segmented CLIs also accept `--segment-cache output/segment-cache`. It reuses packet-copy work products with a checked manifest and per-segment checksums. Cache entries include the input SHA-256, segmentation settings, source track metadata, FFmpeg version, and algorithm version. The comparison rejects cache misses versus hits. The sweep above leaves the cache disabled for consistent comparisons.

## Independently validate an existing output

For the full Dynamic benchmark, run the following from the repository root. FFprobe decodes the existing output and original source, then checks frame count, presentation timestamps, audio timing and continuity, stream properties, and duration.

```bash
python3 -m src.validate_output \
  --benchmark-report results/benchmarks/full-dynamic-6w/dynamic-6w.json \
  --expected-frames 35322 --threads 6 \
  --report results/validation/full-dynamic-6w-strict.json
```

The new report records each check and the independent validation time. A failed check gives a nonzero exit and a JSON report naming the failure. Use a fresh report filename for a repeat. The existing benchmark keeps its original validation mode and end-to-end time. The validator needs FFprobe and uses the absolute media paths recorded in the benchmark.

## Test

```sh
python -m pytest -q
```

The metadata unit tests mock FFprobe. The sequential integration tests generate a small clip and skip when FFmpeg, FFprobe, or `libx264` is unavailable.
