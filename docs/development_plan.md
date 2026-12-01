# Development plan

Work through one phase at a time. Test and review each phase before committing it and moving on.

1. **Foundation and video inspection.** Organize the repository, check the environment, and inspect local media with FFprobe.
2. **Sequential transcoding baseline.** Transcode a video using a fixed FFmpeg configuration and record elapsed time.
3. **Video segmentation and merging.** Establish independently decodable segments and validate ordered reconstruction with audio synchronized.
4. **MPI coordinator–worker implementation.** Add process communication, task execution, and completion reporting.
5. **Static block scheduling.** Assign contiguous task ranges to workers before execution.
6. **Block-cyclic scheduling.** Distribute consecutive task blocks across workers in round-robin order.
7. **Dynamic scheduling.** Assign pending tasks when workers become available.
8. **Guided dynamic scheduling.** Start with larger task batches and shrink them as the remaining workload decreases.
9. **Automated benchmarking.** Run repeated, controlled comparisons and collect timing and utilization metrics.
10. **Scheduling comparison and analysis.** Analyze results across workloads and worker counts and explain observed tradeoffs.

Possible future extensions include fault tolerance, digital image processing (DIP) enhancement, and Azure deployment.
