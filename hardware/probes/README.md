# Reproduce the probes

Run commands from `hardware/`. The suite uses synthetic inputs and no model, cloud API, ports or shared data. Running the GPU commands below consumes the selected **local** device. Coordinate a quiet interval with its owner first. All programs use explicit synchronization around measured batches. Check exit status before accepting any CSV, since some correctness checks run at the end.

```sh
make -B check                     # portable C++17, GNU/Clang, shell checks
make -B x86                       # x86-64 only, baseline binary with guarded SIMD
make -B inspect                   # CUDA 13.x, cuobjdump, no GPU required
# On an allocated GPU guest, with the intended device visible as CUDA ordinal 0
build/gpu info
build/mma
build/gpu-fma 1 1 32 4096 10
build/gpu h2d 1048576 10 8
```

Build into different `OUT=...` directories when varying flags. `make` does not track arbitrary command-line flag changes. Keep each build log including ptxas diagnostics. See [toolchain and disassembly observations](../cuda/compiler.md). CPU-only uses neither CUDA headers nor a driver. The arithmetic host path verifies packing and 128 scalar reference results. The GPU path is required to verify hardware lane selection.

### Record a test

```sh
results=$(mktemp -d)
python3 probes/record.py --out "$results" \
  --build 'make -B check, C++17 -O3 -Wall -Wextra -pthread, default c++' \
  --placement 'local CPU, inherited affinity, worker first touch, no intentional load' \
  host read 65536 2 21
```

[record.py](record.py) accepts `--bin` to match OUT. It creates a private directory per invocation with argv, user-supplied build and placement, hashes of current sources and binary, Git state if available, tool and topology samples, UTC start/end, return code and raw output. Describe actual flags, guest type, zone, image, competing jobs, memory binding, visible-device selection, clocks and warm/cold policy. The hashes cannot prove a binary came from the current source. Retain the build log. GPU records invoke `gpu info` in a separate process before the workload. This can warm system state. For cold-system tests gather inventory afterwards instead. Review identifiers before sharing.

Summary for CSV tests reports min/median/max of **whole samples**. Nearest-rank p95 and p99 are included only after at least ten expected samples in the upper tail (200 and 1,000 observations respectively). This reporting convention still requires an independent uncertainty estimate. FMA host, packer, MMA and inventory keep their own output. A failed process leaves its raw artifacts for diagnosis. Reject a missing or nonzero return code.

## Host cache and bandwidth

```text
build/host read|chase KiB_per_worker workers samples [cpu0,cpu1,...]
```

[host.cpp](host.cpp) assigns private buffers and initializes pages on each worker **after** optional Linux pinning. CPU IDs must be distinct, allowed and match the worker count. Use [topology and memory placement](../host/linux.md) to choose one worker per core before siblings, then compare compact and spread. Keep both constant bytes per worker and constant total bytes as different experiments. Maximum 32 GiB aggregate in the probe, plus transient index storage and runtime overhead. Check the actual guest/container limit.

* `read` sums unsigned 64-bit words modulo 2⁶⁴, checks each pass and reports checksum. Inspect auto-vectorization. Useful decimal GB/s is workers × bytes_per_worker / span_ns. This includes cache hits. Count memory traffic independently. A reduction can limit the result. Compare copy and multiple independent accumulators as controls.
* `chase` builds one random cycle through 64-byte-spaced words. Each pass makes bytes_per_worker/64 dependent steps and checks return to its start. For one worker divide span_ns by steps. For multiple workers use slowest_ns/steps to describe the slowest chain. Additional workers add independent memory-level parallelism. Calling that aggregate latency would be misleading.
* One unreported warmup. Span uses earliest worker start to last finish, excluding thread setup and synchronization outside that window. Compare slowest_ns and start_skew_ns. A large skew relative to span invalidates claims of steady simultaneous load. Small footprints need a timer-overhead control. Grow from L1 through LLC and far beyond. Repeat seeds by rebuilding if layout sensitivity matters.
* For arithmetic see [Zen 5 probe interpretation](../host/zen5.md) and `build/fma`. For storage see the independent [fio procedure](../host/storage.md). Neither runs during `make check`.

## GPU data movement and launch

```text
build/gpu MODE bytes samples repeats [stride_words]
```

[gpu.cu](gpu.cu) accepts 4 B through 1 GiB, multiples of four, 1–100,000 samples and 1–10,000 repeats. These are parser bounds. Large combinations can take a very long time, particularly serial pointer chasing. Plan memory before running. Duplex needs two pinned buffers plus pageable input and verification, and two device buffers. Pinning can fail well below available RAM. All transfers reuse the same buffers after one unreported warmup batch. Device and host buffers use initialized deterministic data, with final results checked after timing. Intermediate transfers are unchecked.

| Mode | Work in each repeat | Numerator for event-based result, with B bytes, R repeats, stride s |
|---|---|---|
| `h2d`, `d2h` | Pinned asynchronous copy in one direction | BR payload bytes |
| `pageable`, `wc` | Upload from pageable or write-combined pinned storage | BR, excludes allocation, registration, filling and CPU access cost |
| `duplex` | Independent pinned upload and download in two nonblocking streams with common start and joined end | BR **each way** in the common window, 2BR aggregate. No individual finish times. |
| `d2d` | Local device copy | BR payload, 2BR nominal read+write traffic |
| `gather` | Device load every s words and compact into device output | BR/s useful input and equal output |
| `mapped` | Same kernel sourcing mapped pinned host memory | BR/s useful remote input plus local writes |
| `chase` | One thread follows a shuffled cycle, one index per 128 B node | BR/128 dependent loads, use ns/load. Require B divisible by 128. |
| `launch`, `graph` | R single-thread increments on the same word, queued individually or one graph replay with R nodes | R operations, require B=4. Includes load, add, store and ordered handoff. |

Only gather and mapped accept s. It defaults to 1, maximum 4096, and B must be divisible by 4s. At fixed B changing s changes useful work. For a fixed number of elements increase B proportionally, then separately hold the footprint constant. Grid-stride access, cache state and device output stores affect results. One random chain does not isolate a pure cache hit latency. Address arithmetic, branches, translation and scheduling remain. Compare L2-sized data to an eviction experiment. Buffer size alone is insufficient to identify a specific level.

`submit_ns` spans host enqueue including start and stop events. `wall_ns` extends through stop event synchronization. `event_ms` includes GPU timeline gaps between those events, including idle time if the host submits too slowly. These intervals overlap. Their difference does not isolate launch latency. Divide bytes by `event_ms × 10⁶` to get decimal GB/s. Treat a zero event interval as below resolution. Use R=1 for per-batch tail distributions and a longer R to stabilize slopes. Repeating an operation inside one sample cannot supply R independent latency observations.

```sh
for b in 4096 65536 1048576 16777216 268435456; do
  for mode in h2d d2h duplex wc pageable d2d; do
    build/gpu "$mode" "$b" 11 4
  done
done
build/gpu gather 268435456 11 4 8
build/gpu mapped 268435456 11 4 8
build/gpu chase 1048576 11 1
build/gpu launch 4 31 64
build/gpu graph 4 31 64
```

These are individual CSV streams with headers. For analysis save each invocation separately. Reverse or randomize order between rounds. Compare small to large, one copy to batches, CPU placement and cold to steady conditions. A graph reuses captured pointers and the measured interval excludes construction and first replay.

## GPU arithmetic

```text
build/gpu-fma chains blocks threads loops samples
```

[fma.cu](fma.cu) keeps 64 FFMA instructions per lane per loop with 1, 2, 4 or 8 interleaved recurrences. Each starts at a lane- and chain-specific small integer and increments by exactly one. All final results fit FP32's exact integer range within the CLI limits. Threads must be a multiple of 32. The program checks every final chain, reports allocated registers and an occupancy API ceiling. One warmup. No cache flush.

1. For one block of 32 threads sweep loop counts 256, 1024, 4096 and 16384 per chain count. Fit event time against 64 × loops. A slope reduces fixed launch cost but includes loop control. Use **time per warp instruction in this configuration**. Deriving cycles requires an independent clock measurement.
2. Repeat with 128 or 256 threads and blocks from one per visible SM to several full waves. Start with shorter loops. Compute useful TFLOP/s as `2 × 64 × loops × blocks × threads / (event_ms × 10⁹)`. Compare measured SM frequency, issue activity, eligible warps and spills.
3. For each binary inspect the loop and ensure dependency distances survived assembly. More chains also change register demand and final store count. The contrast between single-warp and saturated-grid curves separates dependence sensitivity from chip throughput. It says nothing about tensor core rates.
