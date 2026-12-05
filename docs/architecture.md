# Architecture

Phase 1 implements video inspection. Phase 2 implements whole-video sequential transcoding. Phase 3 verifies keyframe splitting and ordered reconstruction. Phase 4A evaluates compression settings and quality. Phase 4B implements the sequential segmented baseline. Phase 4C adds the 4K reference path, and Phase 5A runs segment encoding on local MPI workers.

## Coordinator and workers

Rank 0 prepares the source and uses contiguous static blocks, block-cyclic round-robin assignments, a dynamic queue, or Guided Self-Scheduling. Workers use the same segment encoder as the sequential baseline and return segment identity, path, dispatch/start/finish offsets, and encoding duration. Rank 0 checks assignment coverage, orders the output by segment index, merges it, and uses the shared validator. All ranks share one machine and its local staging directory.

Static and block-cyclic modes scatter predetermined assignments and gather results. Dynamic mode sends one task per worker, dispatches the next on completion, and sends an explicit stop when no work remains. On worker error, the coordinator drains in-flight replies before returning a failed status. Workers sleep between polls while the coordinator prepares or validates the file to reduce CPU contention during those stages. Unexpected rank termination is handled by the MPI launcher.

MPI provides explicit process boundaries, ranks, and message passing, which make task assignment and completion visible for PDC experiments. Multi-machine execution can be evaluated later with explicit decisions about access to media and output paths.

## Segment lifecycle and reconstruction

The Phase 3 round trip assigns each video-only segment a stable index and a duration based on its track time base. It verifies each segment starts on a keyframe and decodes by itself. The merger orders segments by index and concatenates them using the recorded durations. It copies the source audio tracks once to keep their timeline intact across segment boundaries. It checks reconstructed packet content and order, presentation and decode timestamps, and packet durations to within one stream time-base tick. It also decodes the full output. This path verifies stream-copy reconstruction for H.264 MP4 inputs.

Inspect the input, then establish a common segment manifest with stable IDs and ordered time boundaries. Segments must be independently decodable. Check keyframes and timestamps when designing boundaries, and use identical segment boundaries across policies.

Workers write temporary outputs with consistent codec, resolution, quality, preset, audio settings, and FFmpeg thread count. The coordinator gathers successful outputs, checks that every expected ID appears exactly once, and reconstructs the video in segment order. Validate the reconstructed video for stream compatibility, duration, continuity, and audio synchronization.

Phase 4B implements those tasks in one process. The segment encoder retains source time bases and source segment durations. The merger uses those durations for concat offsets and copies all audio from the original input exactly once. Before publishing, the baseline checks the ordered encoded video packet sequence, checks decoded frame counts and absolute presentation timestamps against the source, checks copied audio packet content and timestamps, and decodes the finished video. Optional PSNR and SSIM use independently scaled original frames as the reference. FFmpeg's concat demuxer requires compatible stream parameters and supports explicit segment durations. [FFmpeg concat documentation](https://ffmpeg.org/ffmpeg-formats.html#concat)

Phase 4C keeps VP9 input segments in Matroska until encoding. Matroska can lack per-track duration metadata, and a 60 fps source on a 1 ms time base alternates between 16 and 17 ms timestamp steps. The splitter uses adjacent keyframe cuts from FFmpeg's segment list for join offsets rather than adding rounded packet durations. The pipeline has a source-timestamp preservation policy, with no fixed output frame rate. It compares every decoded output frame timestamp with the source. [FFmpeg segment documentation](https://ffmpeg.org/ffmpeg-formats.html#segment)

For VP9/Matroska input, reconstruction encodes each source audio track once to AAC while copying the concatenated H.264 video. Audio validation checks track count, codec, channel count, sample rate, decoded sample count, endpoints, and continuity. It allows up to 50 ms for codec delay and padding at the endpoints and rejects internal audio gaps or overlaps over 2 ms. The H.264/MP4 path continues to check its copied audio packet for packet.

In the optimized segmented pipeline, each source segment is packet-copied and checked for a keyframe start. The error-fatal encode verifies the segment can decode independently, combining two former decode passes. Strict validation compares decoded source and output using one audio/video frame scan per file and fails on FFprobe error diagnostics. It retains packet ordering and audio validation. Fast validation checks packets and metadata, so it cannot provide the strict decoded-frame or audio-continuity guarantees. The original Phase 3 stream-copy entry point still decodes each independent source segment explicitly.

## Scheduling policy interface

Static block and block-cyclic policies determine assignments before encoding. Dynamic and guided use the same queue and completion messages. Dynamic dispatches one segment per message. Guided removes a consecutive chunk of size `max(1, ceil(remaining / workers))`, using the number of unassigned segments at that dispatch and the fixed configured worker count. A completion requests the next chunk. Rank 0 sends a stop message when the queue is empty. If an encode fails, rank 0 stops dispatching and drains outstanding replies before exiting. Guided scheduling balances segment counts rather than predicted encoding costs.

## Measurement boundaries

Record sequential and parallel end-to-end pipeline time through completed reconstruction and validation. The common internal boundary includes input hashing in setup. Measure launcher startup and shutdown separately if reporting total command time. The coordinator's encoding wall clock includes dispatch and result collection. The sum of worker encode times measures accumulated work and can exceed encoding wall time. Per-rank utilization divides busy encode time by the encoding-stage wall time. Idle time includes waiting and scheduling overhead.

The Phase 2 whole-video run is a separate measurement. Phase 4B provides the equivalent-work baseline for MPI. Its `baseline_end_to_end` covers setup, splitting and source segment checks, sequential encoding, encoded segment compatibility checks, merging, and final validation. `workflow_total` also includes optional quality analysis, publication, and temporary-file cleanup. Both exclude report generation. Use the same baseline boundary and workload for MPI speedup. Compare encode-only times separately when evaluating encoder throughput.

Use `p` for worker processes. Under MPI the total rank count is `p + 1` with a dedicated coordinator. Speedup is `S(p) = T_serial / T_parallel(p)` and efficiency is `E(p) = S(p) / p`. Record the total rank count as well, so the coordinator's resource use is visible.

Hold the input video, segment boundaries, output resolution, codec, preset, quality, FFmpeg thread count, hardware, and software environment fixed within each comparison. Match worker count across scheduling policies and repeat each configuration. Vary workload or worker count deliberately across experiment groups. Control FFmpeg threads so multiple workers do not unintentionally oversubscribe the CPU.
