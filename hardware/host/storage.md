# File I/O, queues and storage

## Quantify each layer

Google's [Titanium SSD performance table](https://docs.cloud.google.com/compute/docs/disks/local-ssd) gives the four-device g4-standard-48 configuration **1,500 GiB raw, 600,000/300,000 read/write IOPS and 2,500/1,320 MiB/s read/write** across the VM. Local storage is optional and disposable. Confirm actual attachments, stable IDs and mounts. The guest interface hides physical controllers, flash layout and internal queues.

For uniform read size S bytes, an optimistic independent-limit model is `min(600000 × S, 2500 × 1048576)` B/s, assuming one counted operation per request. At 4 KiB this gives 2,343.75 MiB/s, at 1 MiB the bandwidth cap implies 2,500 requests/s. At the latter rate and a hypothetical mean latency of 2 ms, Little's law gives 5 outstanding requests on average. At 600k IOPS and 100 µs it gives 60. These are consistency checks at a given load. Latency changes with queue depth and split or merged requests break the one-to-one assumption.

* File offsets map through extent allocation to filesystem blocks. Sparse holes or unwritten extents can return zeros without device reads. Readahead may fetch adjacent data never requested.
* [Linux v6.12 RAID0](https://github.com/torvalds/linux/blob/v6.12/drivers/md/raid0.c#L548-L576) calculates sectors left in the chunk and splits crossing bios. For an equal-size four-member stripe with 256 KiB chunks, a stripe-aligned 1 MiB span covers four chunks, a 4 KiB shift spans five, and a 1 MiB stride of 4 KiB reads can hammer one member. These examples apply to logical stripe addresses. File alignment alone cannot prove them.
* [blk-mq](https://docs.kernel.org/block/blk-mq.html) can merge adjacent bios, stage requests or dispatch to hardware queues. Tag availability, scheduler and CPU mapping matter. Inspect `/sys/block/DEVICE/queue/` for scheduler, max_sectors_kb, max_segments, max_segment_size, logical_block_size, read_ahead_kb and nr_requests, and `mq/*/cpu_list` where exposed. Check both stripe and members. Completion order may differ from issue order.
* [Block stats](https://docs.kernel.org/block/stat.html) count completed sectors in units of 512 bytes. In /proc/diskstats use field 3 for device and field 6 for sectors read. Compare deltas at a single layer, subtract idle traffic and divide by useful bytes. A high ratio may reveal readahead, alignment waste or other workloads. Check every member for imbalance. Busy time alone cannot establish parallel-device saturation.

## Choose a path experimentally

| Method | Where work waits and what to verify |
|---|---|
| Buffered pread | Page-cache lookup and user copy. Measure warm and first passes separately. Linux [posix_fadvise](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html) RANDOM disables normal file readahead, SEQUENTIAL doubles the window. Use separate opens for independent patterns. NOREUSE influences replacement since Linux 6.3. |
| File mmap | Access triggers faults and installs translations. A cache hit can still minor fault. Measure page-table growth, major/minor faults and first access latency. Keep the underlying file immutable while mapped. |
| Direct pread | Avoids normal page-cache data staging where supported. Query [statx](https://man7.org/linux/man-pages/man2/statx.2.html) STATX_DIOALIGN, check returned mask, memory and offset constraints and any read-specific alignment. Align address, offset and length. Missing information requires filesystem checks. [open(2)](https://man7.org/linux/man-pages/man2/open.2.html) documents fallback or rejection and hazards with fork and private buffers. Avoid overlapping buffered and direct access. |
| io_uring | Batch independent submissions and completions, with buffered or direct I/O. Compare against identical pread operations. Include submitter and kernel-worker CPU costs. |

For a one-shot [io_uring](https://man7.org/linux/man-pages/man7/io_uring.7.html) read, tag each SQE with slot and generation in user_data. Track actual submissions, including partial submission. On completion handle negative res as an error, zero as EOF and short reads explicitly. Do not retry misaligned direct tails blindly. Recycle the CQE after copying its fields. Recycle the **buffer** only after all consumers including any asynchronous transfer finish. Drain outstanding completions on cancellation. Bound outstanding bytes as well as operation count.

[Fixed buffers](https://man7.org/linux/man-pages/man2/io_uring_register.2.html) trade setup and locked memory for less repeated mapping work. Check RLIMIT_MEMLOCK and use corresponding fixed operations. Storage registration gives no CUDA registration guarantee. [SQPOLL and IOPOLL](https://man7.org/linux/man-pages/man2/io_uring_setup.2.html) target submission and device completion respectively. The former spends CPU polling and can require wakeup after idle. The latter requires suitable direct I/O and backing stack support. Record unsupported flags or container restrictions.

## Read-only sweep

Choose a fully written immutable scratch file of at least 1 GiB. Verify the mount, extents and actual device activity. The script's block count check cannot detect every unwritten extent. Use a separate result directory off the devices under test. Run on an idle guest. This creates substantial read load for roughly three minutes.

```bash
findmnt -T "$INPUT"
filefrag -v "$INPUT"
bash read-sweep.sh "$INPUT" "$RESULTS"
```

[read-sweep.sh](read-sweep.sh) uses [fio 3.x](https://fio.readthedocs.io/en/latest/fio_doc.html) read-only checks, disables file creation and cache invalidation, and records commands, guest disk counters and JSON. Compare 4 KiB random reads and bursts of eight contiguous 1 MiB reads starting at random offsets, then mixed jobs. Boundary effects can shorten bursts. The first MiB-aligned prefix covering all complete MiB is eligible. Keep per-job results. Check errors, achieved depth distribution, CPU time, IOPS, byte rate, total and completion latency percentiles, and **sample count** before interpreting tails. Timed runs include a separate warmup in the diskstats interval. Include warmup bytes or align sampling windows before comparing to fio totals. The jobs replace completed requests at bounded depth. Replay timestamped arrivals separately to expose backlog under bursts. Repeat at reversed depths and with other submitter counts if a single thread saturates.
