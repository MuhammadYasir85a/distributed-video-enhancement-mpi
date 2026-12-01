# Architecture

Phase 1 implements video inspection. Phase 2 implements the whole-video sequential baseline with shared FFmpeg encoding settings. Phase 3 verifies keyframe splitting and ordered reconstruction. The coordinator and worker workflows below describe the later design.

## Coordinator and workers

The coordinator will own the task list, track availability and completion, and apply a scheduling policy. MPI rank 0 will act as the coordinator and the remaining ranks will process assigned segments. Each worker will receive a segment and its encoding settings, invoke FFmpeg, and return the segment ID, output path, processing time, and success or failure status. The initial target is a single multicore machine with a shared filesystem.

MPI provides explicit process boundaries, ranks, and message passing, which make task assignment and completion visible for PDC experiments. Multi-machine execution can be evaluated later with explicit decisions about access to media and output paths.

## Segment lifecycle and reconstruction

The Phase 3 round trip assigns each video-only segment a stable index and a duration based on its track time base. It verifies each segment starts on a keyframe and decodes by itself. The merger orders segments by index and concatenates them using the recorded durations. It copies the source audio tracks once to keep their timeline intact across segment boundaries. It checks reconstructed packet content and order, presentation and decode timestamps, and packet durations to within one stream time-base tick. It also decodes the full output. This path verifies stream-copy reconstruction for H.264 MP4 inputs.

Inspect the input, then establish a common segment manifest with stable IDs and ordered time boundaries. Segments must be independently decodable. Check keyframes and timestamps when designing boundaries, and use identical segment boundaries across policies.

Workers write temporary outputs with consistent codec, resolution, quality, preset, audio settings, and FFmpeg thread count. The coordinator gathers successful outputs, checks that every expected ID appears exactly once, and reconstructs the video in segment order. Validate the reconstructed video for stream compatibility, duration, continuity, and audio synchronization.

## Scheduling policy interface

The coordinator will supply the ordered task IDs and worker IDs. Static block and block-cyclic policies return assignments before execution. Dynamic and guided dynamic policies choose the next assignment when a worker becomes available. The policies determine which worker gets which task IDs and how many tasks to dispatch at once. The coordinator owns transport and bookkeeping, and the worker uses the same FFmpeg execution path for every policy.

## Measurement boundaries

Record sequential and parallel end-to-end wall time from before inspection and segmentation through completed reconstruction and validation. For the parallel run, measure externally so MPI startup and shutdown are included. Exclude benchmark report generation from the timed run. Record segment processing times, worker busy and idle time, scheduling overhead, and load imbalance within that boundary. Document the exact definitions when the benchmark harness is implemented.

The Phase 2 whole-video baseline reports FFmpeg transcoding wall time separately from end-to-end time. The latter includes inspection, setup, encoding, metadata checks, full output decoding, and publication. For later speedup measurements, add an equivalent-work sequential run that uses the same segment manifest, encoding settings, reconstruction, and validation as MPI.

Use `p` for worker processes. Under MPI the total rank count is `p + 1` with a dedicated coordinator. Speedup is `S(p) = T_serial / T_parallel(p)` and efficiency is `E(p) = S(p) / p`. Record the total rank count as well, so the coordinator's resource use is visible.

Hold the input video, segment boundaries, output resolution, codec, preset, quality, FFmpeg thread count, hardware, and software environment fixed within each comparison. Match worker count across scheduling policies and repeat each configuration. Vary workload or worker count deliberately across experiment groups. Control FFmpeg threads so multiple workers do not unintentionally oversubscribe the CPU.
