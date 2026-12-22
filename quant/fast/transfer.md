# Compressed host expert transfers on G4

[transfer.cpp](transfer.cpp) isolates the time from knowing the selected host
experts to having their compressed bytes in VRAM. It runs without a model.
Run it on an idle G4 development guest, separately from the inference server
and loader. Keep JSONL output outside Git.

```bash
CUDA=/usr/local/cuda-13.0
g++ -std=c++20 -O3 -march=native -fopenmp -I"$CUDA/include" \
    quant/fast/transfer.cpp -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" \
    -lcudart -o transfer
timeout 80 ./transfer > transfer.jsonl
```

The default blob size of 16,766,464 bytes is the nearest multiple of 16 to
the mean GPU archive span in the initial 15,360-expert size catalog.
The destination stride of 20,409,856 bytes matches its maximum.
Use `--bytes N --stride N` to match another archive. Both accept multiples
of 16 bytes, with stride at least the copy size and at most 32 MiB.

## What is timed

| Mode | Source | Operation for each selected expert |
|---|---|---|
| `register` | Anonymous mapping registered once using `cudaHostRegister` | One asynchronous H2D copy |
| `alloc` | Pre-filled `cudaHostAlloc` | One asynchronous H2D copy |
| `staged` | Ordinary anonymous mapping | One `memcpy` to a separate pinned slot followed by an asynchronous H2D copy |

Each mode reads its own ring of 32 source blobs at a coprime stride. With
the defaults this is about 512 MiB per mode, larger than the CPU's last-level
cache. Sources are deliberately noncontiguous. Within a batch all uploads
use the same nonblocking CUDA stream, so the next staged CPU copy can overlap
the preceding upload. There is one host synchronization at the end of the
batch. No decompression or expert computation runs here.

For each count from one through six, four warmup batches precede 49 timed
batches per mode. Order rotates in both directions. Each mode also checks
every byte of two separate batches by D2H copy and comparison outside the
timed interval. The output contains aggregate statistics only.

* `p50_us` and `p95_us` give nearest-rank wall-clock microseconds from
  selection of the first source pointer through stream synchronization.
  The timer includes any staging, host calls and waiting for DMA.
* `submit_p50_us` and `submit_p95_us` stop after the last enqueue.
  Their intervals are contained in the full times.
* `GB_s` is decimal compressed bytes divided by the median full time.
  The setup row records the one-time registration and allocation costs.
* The second pass runs 23 background threads continuously reading separate
  32 MiB buffers with AVX-512 loads. `read_GB_s` gives the aggregate logical
  rate of these readers over all three modes and warmups for that count.
  OS scheduling and cache hits influence the rate. This approximates DRAM
  contention and does not model the exact CPU expert kernel. Use
  `--readers 0` for the isolated pass alone and `--reps N` for 1–256 repeats.

Use each batch's full measured time when evaluating a serial transfer.
For overlap with CPU work, replay the timing at the actual layer's upload
count and account separately for GPU decompression and launch order.
A mean bandwidth cannot describe the cost of a rare six-expert upload.

## Optional capacity probe

Only on an idle, disposable guest with no pending large allocations, run

```bash
timeout 120 ./transfer --pin-gib 60,80,95 > pin.jsonl
```

This separate mode allocates and touches one new contiguous host range
at a time, registers the entire range with CUDA, verifies a page transfer at
each end and the midpoint, then unregisters and unmaps before proceeding.
It refuses requests above 95 GiB or with less than 24 GiB of reported
available memory left beyond the requested range. It stops on the first
failure. The output reports touch, register and unregister times separately.
A pass establishes that the tested range could be registered at that point
on that guest. It does not establish a maximum, a guaranteed serving budget
or the behavior of `cudaHostAlloc` at that size.
