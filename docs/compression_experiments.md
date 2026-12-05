# Phase 4A — Compression experiments

This phase runs controlled H.264 encodes before MPI is introduced. Each experiment records how long encoding took, how much data it produced, and, when requested, how closely the decoded result matches a common reference. The earlier 720p encode is a historical Phase 2 measurement. The approximately 5× speedup on eight cores is a future research target.

## Fedora setup

From the Git checkout, use Python 3.10 or later and an FFmpeg build with FFprobe, `libx264`, `psnr`, and `ssim`. The project's existing Fedora instructions cover installing Python and checking FFmpeg. Fedora's `ffmpeg-free` build may lack `libx264`. On a machine with working FFmpeg, start by checking the available build:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_environment.py
ffmpeg -hide_banner -filters | awk '$2 == "psnr" || $2 == "ssim"'
```

Run the tests in your VS Code integrated terminal:

```bash
python -m pytest -q
```

## Run the first 30-second experiment

```bash
python scripts/run_compression_experiments.py \
  data/input/benchmark.mp4 --experiment B --duration 30 --quality
```

Use `--output-dir output/my-compression-runs` to choose a different video destination. Keep generated media under `output/` or outside the repository. Without `--quality`, the program skips PSNR and SSIM. Without `--duration`, the selected configuration processes the entire input.

When you're ready to compare all five on a short clip, run:

```bash
python scripts/run_compression_experiments.py \
  data/input/benchmark.mp4 --all --duration 30 --quality
```

The 30-second option makes one compressed, stream-copy MP4 excerpt from the start of the input before encoding. Packet boundaries can shift the measured duration slightly, so the report records the requested and actual durations, the cut command, and SHA-256 hashes for both the original and the effective input. Every configuration in a run uses the same prepared file. The temporary clip is removed after the run. The short-cut path requires input codecs that can be copied into MP4.

## Compare the configurations

| ID | Preset | CRF | Width × height | FFmpeg thread setting |
| --- | --- | ---: | --- | ---: |
| A | veryfast | 18 | 1280×720 | 2 |
| B | veryfast | 23 | 1280×720 | 2 |
| C | veryfast | 28 | 1280×720 | 2 |
| D | medium | 23 | 1280×720 | 2 |
| E | slow | 23 | 1280×720 | 2 |

All five use `libx264`, `yuv420p`, source frame timing, default encoder GOP settings, and AAC at 128 kbps per audio stream. The thread value is applied per FFmpeg stage or stream. Start with **A/B/C** to isolate CRF and **B/D/E** to isolate preset. Use rows with the same effective input hash and settings other than the variable being studied. Repeat runs under consistent machine conditions for performance comparisons.

**CRF** is x264's quality control. A lower value generally gives a closer match and larger output, with the exact tradeoff depending on the video. An encoder **preset** controls how much time x264 spends looking for ways to compress the frames efficiently. Compare size, bitrate, quality, and encoding time together.

**Bitrate** is bits of data per second of video. The reports include FFprobe's video-stream bitrate when available and a separate average over the entire MP4, calculated as file bytes × 8 ÷ duration. The latter includes audio and container overhead. Two files with the same size can have different resolutions, durations, or visual quality.

### Reference and metric interpretation

FFmpeg decodes the prepared input and scales it to the configured output resolution and pixel format, using the same filter as the encoder. The comparison uses these reference frames in memory. It introduces no additional lossy encode. The video from the original benchmark is already compressed, and the scaling step defines the reference resolution used to judge compression.

Both inputs must have the same number of decoded frames and aligned presentation timestamps relative to their first frame. After checking that timeline, the metric filters pair decoded frames by display index. Per-frame statistics must confirm every frame was compared by both filters. There is no frame-rate conversion or end-frame repetition in the comparison. Files whose timelines cannot be matched are reported as failures.

**PSNR** measures pixel error in decibels. A higher number indicates a closer pixel match. A perfectly matching decoded result is recorded as the string `"inf"` because JSON has no numeric infinity. **SSIM** measures similarity in image structure, with values closer to 1 indicating closer matches. Both metrics are video-only. They describe this 720p comparison and do not measure audio quality or the detail lost when downscaling from 1080p. See the [FFmpeg PSNR and SSIM filter documentation](https://ffmpeg.org/ffmpeg-filters.html#psnr).

### Ratios and timing

- **Input file / output file** divides the effective compressed input file size by the output MP4 size. Short runs use the prepared clip's size rather than the size of the full film.
- **Estimated raw video / output file** estimates 8-bit 4:2:0 video bytes as width × height × 1.5 × frame count, then divides by output MP4 bytes. The estimate excludes raw audio while the output MP4 includes any encoded audio and overhead. It is blank if the encoded frame count is unavailable.
- **Encoding time** measures only the FFmpeg encode invocation. **Quality evaluation time** covers frame timeline checks and the metric pass. **Total experiment time** includes encoding, output inspection, full decode validation, optional quality, and publication. Shared input preparation, FFmpeg version discovery, hashing, and writing reports are outside per-configuration times. The JSON includes shared setup and clip extraction times separately.

### Find the results

The CLI prints the run paths. By default they are:

- `output/compression/run-*/B.mp4` for the validated video.
- `results/compression/run-*/report.json` for metadata, input identity, command arguments, settings, and detailed results.
- `results/compression/run-*/summary.csv` for a side-by-side comparison in a spreadsheet.

Each invocation uses unique paths. A failed encode or quality evaluation has a status and error in the reports and leaves no published MP4 for that configuration. Input preparation errors stop the run before per-configuration reporting. If FFprobe supplies no video-stream bitrate, use the separately labeled whole-file bitrate.

## Inspect the CPU before MPI

```bash
lscpu
lscpu -e=CPU,SOCKET,CORE,ONLINE
free -h
```

`CPU(s)` counts logical CPUs. For physical cores, count distinct socket-and-core pairs in the second command. On hybrid CPUs, individual cores can have different thread counts, so multiplying all physical cores by a single reported threads-per-core number can overcount. In `free -h`, the `available` column estimates memory currently available for new workloads.

These experiments identify encoding configurations worth carrying into the MPI comparison. Later, hold the chosen settings fixed across worker counts and compare serial and MPI runs using the same segment workload and reconstruction checks.
