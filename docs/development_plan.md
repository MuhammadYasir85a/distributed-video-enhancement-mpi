# Development plan

Work through one phase at a time. Test and review each phase before committing it and moving on.

1. **Foundation and video inspection.** Organize the repository, check the environment, and inspect local media with FFprobe.
2. **Sequential transcoding baseline.** Transcode a video using a fixed FFmpeg configuration and record elapsed time.
3. **Video segmentation and merging.** Establish independently decodable segments and validate ordered reconstruction with audio synchronized.

- **Phase 4A — Quality-aware compression.** Compare H.264 settings with timing, size, PSNR, and SSIM.
- **Phase 4B — Sequential segmented transcoding.** Encode one segment at a time and validate the reconstruction to establish the equivalent-work baseline.
- **Phase 4C — 4K reference integration.** Exercise the sequential baseline on VP9/Opus Matroska and validate source frame timing, AAC audio, and quality measurements.
- **Phase 5A — MPI coordinator and workers.** Demonstrate local MPI encoding with contiguous assignments, completion reporting, and equivalent-work timing.
- **Phase 6 — Scheduling.** Compare static block, block-cyclic, and dynamic assignment. Add guided dynamic scheduling as the next policy comparison.
- **Later benchmarking and analysis.** Run repeated, controlled comparisons and analyze timing, utilization, and tradeoffs across workloads and worker counts.

Possible future extensions include fault tolerance, digital image processing (DIP) enhancement, and Azure deployment.
