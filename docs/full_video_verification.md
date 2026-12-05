# Full video MPI transcoding verification

Two-worker Adaptive met both full-video project targets. It achieved **89.42% encoding efficiency** against its matching sequential control and completed the **588.721-second** source in **464.095 seconds**, or **7 min 44 s**. Independent strict validation confirmed that the completed MP4 decoded to **35,322 video frames** and retained video timing and audio continuity. [Adaptive benchmark](../results/benchmarks/full-adaptive-2w-01/adaptive-2w.json) · [Strict validation](../results/validation/full-adaptive-2w-01-strict.json)

## Workload and comparison

The source is a 3840×2160 VP9 video with Opus audio. Both MPI runs used the same 20 keyframe-aligned segments, a 30-second split target, and two FFmpeg threads per worker. Both encoded 1280×720 H.264 with libx264, CRF 23, the `veryfast` preset, and a single AAC audio track. The output was 228.62 MB from a 1,883.30 MB source. This file-size reduction includes downscaling. [Dynamic benchmark](../results/benchmarks/full-dynamic-6w/dynamic-6w.json) · [Adaptive benchmark](../results/benchmarks/full-adaptive-2w-01/adaptive-2w.json)

| Metric | Dynamic | Adaptive |
| --- | ---: | ---: |
| MPI workers | 6 | 2 |
| Total MPI processes | 7 | 3 |
| Matched sequential encode time | 743.633 s | 773.781 s |
| MPI encode time | 250.281 s | 432.673 s |
| Encoding speedup | 2.971× | 1.788× |
| Encoding efficiency | 49.52% | **89.42%** |
| Matched sequential end-to-end time | 773.755 s | 804.911 s |
| MPI end-to-end time | **279.456 s** | 464.095 s |
| End-to-end speedup | 2.769× | 1.734× |
| End-to-end efficiency | 46.15% | **86.72%** |
| Worker encoding utilization | 89.09% | 98.67% |

Each speedup uses its own matched sequential control. Efficiency is speedup divided by the number of workers. Dynamic had the shortest measured runtime, and Adaptive was the configuration that met the 80% encoding efficiency target. The full-video configurations differ in scheduling policy and worker count, so this comparison measures their combined effect. [Dynamic sweep CSV](../results/benchmarks/full-dynamic-6w/summary.csv) · [Adaptive sweep CSV](../results/benchmarks/full-adaptive-2w-01/summary.csv)

## Complete output checks

| Check | Result |
| --- | --- |
| Full source and output decode | Passed for both MPI outputs |
| Decoded frames | 35,322 in each output and the source |
| Video presentation timestamps | Strictly increasing and matched to the source within the validator’s time-base tolerance |
| Audio timing and continuity | AAC stereo at 48 kHz with zero decoded gaps or overlaps in each output |
| Duration | 588.707125 s per output, within the validator’s tolerance of the 588.721 s source |
| Output streams on disk | FFprobe found one 1280×720 H.264 video stream with 35,322 video packets and one AAC audio stream |

Both strict reports passed all 10 checks. The strict reports’ recorded benchmark SHA-256 values match the benchmark JSON files. The source SHA-256 also matches the current reference file. Independent strict validation took **533.644 s** for Dynamic and **519.149 s** for Adaptive. The performance table uses the fast-validation runs, and the strict validation times are reported separately. [Dynamic strict report](../results/validation/full-dynamic-6w-strict.json) · [Adaptive strict report](../results/validation/full-adaptive-2w-01-strict.json)

The two complete MP4s on disk are byte-identical. Both have SHA-256 `d68d0ca5f2e025c4b6175e3482a44b1b0493afa3465d7a9c6ab26bf2d6deb4ed`. For these runs, the change in scheduler and worker count produced the same complete encoded file.

The implementation also passed all **142 automated tests** with Open MPI loaded, including six local MPI integration cases with frame-count, decoding, and audio checks.

## Reproduce the output verification

Run from the repository root. This command decodes the existing Adaptive MP4 and its original source, checks timestamps and continuity, and writes a new report.

```bash
python3 -m src.validate_output \
  --benchmark-report results/benchmarks/full-adaptive-2w-01/adaptive-2w.json \
  --expected-frames 35322 --threads 6 \
  --report results/validation/full-adaptive-2w-01-strict-repeat.json
```

Check the two current MP4s for byte equality by comparing their digests.

```bash
sha256sum output/scheduler-sweeps/full-dynamic-6w/dynamic-6w.mp4 \
  output/scheduler-sweeps/full-adaptive-2w-01/adaptive-2w.mp4
```
