# Storage reads into usable memory

[Run the probe](../loader/native/README.md) · [Measurements](2026-12-20/transport.json) · [Real engine trials](resident.md)

**Use smaller requests for high-priority weights.** On one running G4,
96 gRPC readers delivered a selected 24 GiB in
2.65–2.74 s and all 96 GiB in 7.84–8.27 s on two regions of the pinned
1214 expert section. The 24 GiB is a synthetic set. Real token readiness
depends on the weights the prompt needs. These measurements predate the
[shared serving and devbox downloader](download.md).

**Keep background Engram data on NVMe.** With 136 GiB of expert bytes
held in RAM and another 20 GiB reserved, a [bounded writer](#what-fits-when-experts-occupy-ram)
staged and verified the full 188.83 GiB table. Its 24 slots used 384 MiB.
This also worked with [both transfers in progress](#starting-the-transfers-together)
on a 24 GiB Engram prefix.

**Budget for the reader, too.** The [bit-exact quant trial](../../quant/README.md#what-fit)
left much less RAM than the pressure test. With that placement, start
with libcurl for the last part of the transfer or show that gRPC can
release enough memory before reaching the [tightest point](#a-tighter-archive-budget).

Reader time includes client and worker initialization and ends at the last
completed range. Provisioning, common metadata, teardown, hash verification,
GPU transfer and inference are outside that clock. All comparisons use
fresh destinations and verify the selected bytes. The two slices are
disjoint from each other. Some of their bytes were read in earlier trials.
One G4 in us-central1-b gives useful within-host comparisons, with no
guarantee on a fresh machine.

## What held up the first weights

The test scales [priority.json](../loader/native/priority.json) by 48.
Each group of 24 GiB contains 18 GiB of other data followed by 6 GiB
marked required. The four required spans are issued first. Each job
writes into its final offset, so changing the order needs no extra copy.
The following pairs use 96 gRPC readers. Values on each row are in the
same order, first the slice at 0 GiB, then the slice at 144 GiB. The
second region reverses the order of the four caps.

| Required cap | Other cap | Required 24 GiB ready, s | All 96 GiB ready, s |
|---:|---:|---:|---:|
| 128 MiB | 128 MiB | 3.71 / 4.08 | 7.36 / 7.54 |
| 8 MiB | 128 MiB | 2.65 / 2.74 | 7.84 / 8.27 |
| 32 MiB | 128 MiB | 2.83 / 2.96 | 9.38 / 7.63 |
| 64 MiB | 128 MiB | 5.58 / 6.49 | 7.64 / 8.08 |

Smaller urgent requests bought 1.06–1.35 s on the selected set at
a cost of 0.49–0.73 s on the full sample. Issuing uniform 128 MiB jobs
in file order on the first slice left the required bytes outstanding
until the end at 7.28 s. A separate priority run on that slice reached
the same milestone at 7.23 s. Ordering alone cannot guarantee an early
finish when completion depends on the slowest outstanding request.

The matched Python control reads into the same shared RAM destination,
with 8 MiB requests. At 96 workers it took 19.56 and 12.50 s. In the
slower run 99% of the bytes were complete by 11.08 s. At 128 workers
Python reached the required set in 2.61 s and finished in 8.56 s on the
first slice. That single run is competitive. The experiment doesn't
establish a language-only speedup.

### Why stop increasing requests

On the slice at 144 GiB, 96 gRPC readers with 32 MiB requests took
11.35 s before a size sweep and 7.18 s afterwards. That last run was
the best here at 13.37 GiB/s. A 128 MiB run took 8.13 s. At 512 MiB
the last priority range arrived at 12.29 s and the transfer ended at
12.90 s. At 48 readers, 1 GiB requests took 12.01 s with gRPC and
15.67 s with libcurl. A 512 MiB gRPC run had a 22.8 s outlier.

For comparison, 128 MiB libcurl requests with 96 workers took 31.52 s
on that same slice. One request alone lasted 31.52 s. On the other
slice the same settings took 9.96 s and used 117 CPU-seconds versus
183–202 CPU-seconds for nearby gRPC controls. More transfer per request
can save header waits but leaves fewer independent jobs to distribute.
Track CPU headroom, time to 99% of bytes and last required completion.
The gRPC path used direct data sockets in a separate G4 check.

Increasing the number of readers also had limits. On the first 96 GiB
region, 64 MiB gRPC jobs took 7.49 s with 96 readers and 7.70 s with
128. The required quarter took 2.88 and 5.83 s respectively. The 256 MiB
case at 96 readers finished in 7.80 s, with the required quarter still
pending at 7.53 s. More readers or larger jobs can make the foreground
wait longer even when the total looks similar.

### Compiling for the G4 CPU

The portable binary was built on an E2. Rebuilding the same C++ source
and SDK on the G4 with Bazel `--copt=-march=native` let GCC 13 choose
`znver4` on the guest's EPYC 9B45. Both binaries ran on the G4 with
96 gRPC readers and the 8/128 MiB priority plan. The first 96 GiB region
used portable, tuned, tuned, portable. The second reversed that order.

| Median across four runs | Portable | G4 build |
|---|---:|---:|
| Required 24 GiB, s | 2.95 | 4.18 |
| All 96 GiB, s | 8.43 | 9.42 |
| Child CPU, s | 186.2 | 146.3 |
| User CPU, s | 93.9 | 66.4 |

The tuned build saved CPU but showed no elapsed-time advantage. Keep
the portable build for routine probes. Reconsider tuning if CPU work
competes with inference. The spread across these runs also shows why the
earlier 2.65–2.74 s examples cannot guarantee a particular latency.

### The destination can dominate the comparison

Holding the 24 GiB slice at offset 32 GiB, schedule, 8 MiB cap and 96
workers constant, two private tmpfs mounts differed in their large-page
policy. Linux reported no large shared pages in the first pair and 24 GiB
of them in the second. The controls ran in reverse client order.

| Client | Page policy | Minor faults | Kernel CPU s | Reader s |
|---|---|---:|---:|---:|
| libcurl, system directory | never | 6,297,885 | 206.40 | 6.68 |
| gRPC | never | 6,850,074 | 229.10 | 5.34 |
| gRPC | always | 833,584 | 19.79 | 2.58 |
| libcurl, system directory | always | 18,754 | 15.77 | 2.50 |

The default fresh memory file also showed high kernel CPU. Committing
its pages in advance reduced kernel time but cost 4.24–4.26 s per 24 GiB
before the measured read. Charge that time unless it is demonstrably
hidden behind independent work. These are shared mappings. Basalt's
[RAM allocator](../../basalt/src/core/ram_load.cpp) already requests
large pages conditionally. Check what its anonymous or pinned allocations
actually receive before changing policy.

In particular, the fresh 96-reader libcurl control took 7.32 s and
215 kernel CPU-seconds. Prefaulting cut that to 5.69 s and 16 kernel
CPU-seconds inside the reader, or about 9.94 s including setup.
The large-page result above is the more promising direction. With a
new memory handoff, check `ShmemHugePages` for shared destinations,
`AnonHugePages` for anonymous mappings, minor faults and system CPU time.
A tmpfs mount policy alone says little about an anonymous or memfd target.

## Engram as a second workload

On an 8 GiB Engram sample starting 12 GiB into the table, libcurl with
64 MiB jobs wrote to a memory file in 7.67, 4.06 and 1.97 s at 8, 16
and 32 readers. At 16 readers gRPC took 2.77 s. Python with 32 readers
and 8 MiB jobs took 4.79 and 3.84 s. Even modest network concurrency
could keep the G4 stripe busy. Use the disk and foreground checks below
before spending more CPU on the background path.

During four runs on the first 96 GiB region, 96 gRPC readers used 8 MiB
for required ranges and 128 MiB for the rest. A separate 32-worker libcurl
client requested 256 scattered Engram pages one second after the readers
started. Only the two middle runs had an additional 16-worker libcurl
client downloading the first 24 GiB of Engram in 64 MiB requests.
All readers waited until transfers ended before hashing.

| Background | Required experts, s | All experts, s | Foreground pages, s | Background GiB/s |
|---|---:|---:|---:|---:|
| Off | 2.63 | 7.60 | 0.480 | — |
| On | 2.42 | 7.78 | 0.450 | 1.70 |
| On | 2.87 | 8.02 | 0.404 | 2.17 |
| Off | 2.68 | 7.71 | 0.396 | — |

These are network contention trials with RAM destinations. The background
rate covers the entire 24 GiB, including time after the expert transfer.
The NVMe test below addresses memory capacity separately.

### Foreground misses

With fresh clients, 24 synthetic 4 KiB pages took 565–810 ms in the
single-process Python pool used as a control, 78–114 ms in libcurl with
the system certificate directory and 184 ms in gRPC. At 256 pages,
Requests with the directory took 482 ms and libcurl took 488–492 ms.
A later 256-page libcurl check took 385–432 ms at 32 workers and
348–391 ms at 96 workers. The ranges overlap. The 96-worker gRPC case
took 499 ms. The two higher-width libcurl runs used 1.71–1.92 CPU-seconds
against 0.21–0.39 for the two 32-worker runs. Wider pools have a real
CPU cost even for a single MiB of pages.

For a reuse check, split 192 distinct pages into eight sequential batches
of 24 in one Python thread pool. Use a fresh pool per setting. The default
first batches took 571 and 598 ms. Switching to the directory took 93
and 86 ms. Later batches created no new sessions, yet the last page
still took 67–278 ms across both configurations. All 192 pages matched
the local reference. Actual prompts have different locality and cache
hits. Predictable prompt pages are candidates for an early fetch.

### What fits when experts occupy RAM

The [memory pressure trial](../loader/native/pressure.py) loaded 136 GiB
of real expert bytes into one host destination in 11.86 s, then held
them throughout all disk trials. Another 20 GiB of committed anonymous
memory simulated other consumers. Linux reported 16.33 GiB available
before the first write. The expert sample was contiguous and included
no placement logic or CUDA registration.

A C++ libcurl writer used 24 reusable 16 MiB slots, 384 MiB in total.
For each trial it preallocated a fresh, unlinked file on the existing
four-device NVMe array, wrote by offset, trimmed the last page and
flushed. The table shows wall time through `fsync` and host-wide samples
every 100 ms. Verification ran separately.

| Engram bytes | Writes | Time, s | Final flush, s | Peak dirty + writeback | Minimum MemAvailable |
|---|---|---:|---:|---:|---:|
| First 24 GiB | Buffered | 19.90 | 1.893 | 4.10 GiB | 15.88 GiB |
| First 24 GiB | Direct | 24.89 | <0.001 | 3.53 MiB | 16.37 GiB |
| Full 188.83 GiB | Direct | 155.87 | <0.001 | 10.42 MiB | 16.43 GiB |

The two prefix readbacks matched. The full table's SHA-256 matched the
pack's section digest, and the resident sample passed its final recheck.
The slower prefix run included a 10.53 s range. These trials establish
a memory benefit for direct writes on this host. They give little
evidence for choosing a mode by speed.
The full transfer sustained 1,241 MiB/s including the flush. Peak anonymous
memory during that write was 421 MiB over the starting value, including
the slots and other host activity. Each slot can be reused after its
write completes, regardless of the total table size.

### Starting the transfers together

A final test combined the 20 GiB reserve, a **136 GiB resident download**,
the first 24 GiB of Engram written directly to NVMe and a separate
foreground fetch starting one second after launch. The foreground
selected 256 evenly spaced pages **beyond** that prefix. All pages
matched the local model. The disk and expert digests matched the
separate trials. The 136 GiB destination stayed allocated until the
writer finished. Hash verification waited for the concurrent transfers.

| 96 gRPC readers | Selected 34 GiB, s | All 136 GiB, s | Engram flush complete, s | Page batch, s | Minimum MemAvailable |
|---|---:|---:|---:|---:|---:|
| File order, 128 MiB | 12.32 | 12.32 | 18.49 | 0.655 | 12.37 GiB |
| Required first, 8 MiB then 128 MiB | 4.28 | 11.42 | 18.48 | 0.599 | 12.35 GiB |

These are individual runs. The second changes both order and range size.
Like the 96 GiB trials, this scales the example plan, here by 68.
The required quarter is synthetic and the page batch represents misses.
Both trials used the same committed reserve and writer configuration.

Apply this to a zero-spill pack by streaming the RAM portion straight to
its final allocation, using bounded staging for GPU copies and keeping
the bulk Engram table on NVMe. Account separately for the foreground
page cache, pinned buffers, conversion, KV and workspace. The original
guest used buffered writes. Newly built [serving images](../loader/README.md)
prefer direct writes for aligned bulk pages. A combined first-answer trial
still needs the actual repack.

### A tighter archive budget

The [separate archive experiment](../../quant/README.md#what-fit) fit
167.42 GiB of CPU experts and 79.84 GiB of GPU experts. Its lowest
sampled Linux MemAvailable was 2.52 GiB. Our 136 GiB plus 20 GiB trial
left more space, even before accounting for its lack of real inference.

On the two 96 GiB priority trials using 8 MiB urgent and 128 MiB other
requests, host-wide anonymous memory rose 2.60–2.67 GiB above the
pre-transfer value with 96 gRPC workers. The expert sample itself was
in shared memory and excluded from that counter. On the two uniform
128 MiB libcurl trials with 96 workers, the rise was only 21–22 MiB.
These are different transfer plans. For another comparison, on the same
24 GiB plan with 8 MiB requests and large pages, the measured increases
were 886 MiB for gRPC and 21 MiB for libcurl.

These are sampled peaks from separate runs. Their overlap with the
archive's low point is unknown. The direct Engram writer alone looks
plausible within the observed margin. The high-throughput gRPC settings
could consume that margin on their own. Keep the final destination
single-copy. Check the memory budget again as the archive fills, free
bulk transfer resources before prefill, and measure GPU staging,
foreground misses and prompt workspace together before picking the client.

## What the CPU builder revealed

The Ubuntu 24.04 builder was an E2 with 16 vCPUs on AMD EPYC 7B12 in
us-central1-f. Use it for build and correctness checks and to isolate
setup costs. It has a different CPU and network from the G4.

On the E2, opening 32 HTTPS connections exposed a large one-time cost.
Across two controls around two candidate runs, median libcurl TLS setup
was 429–443 ms with the default certificate bundle and 10–12 ms with
Ubuntu's indexed system certificate directory. Each connection read one
MiB. Both modes verified the server. They also rejected an untrusted
loopback server. A reusable connection pays this cost once.

On the [2 GiB fixture](../loader/native/priority.json) with 16 workers,
the Python control took 2.29 s with 8 MiB requests. Switching to the
directory in Requests took 2.28–2.33 s. The same change in libcurl moved
the first payload from 233 ms to 45–48 ms and total time from 1.70 s to
1.32–1.50 s. At 32 MiB, the directory variant finished in 1.16–1.23 s
and gRPC in 1.29–1.31 s. Repeated reads may benefit from upstream state.
The speed ratios apply to this sample on this machine.

The two object generations and pack identity were checked before the
cases. A separate sparse check starting 120 GiB into the expert section
included gaps, a single byte and unaligned lengths. All three readers
agreed on all 4,598,986 selected bytes. The SDK build used C++17 after
the C++20 build failed in its gRPC dependency. The reader account couldn't
run the bucket metadata diagnostic. During a separate 2 GiB gRPC check,
sampled Linux TCP receive counters showed over 2 GiB on peers in Google's
[direct connectivity ranges](https://docs.cloud.google.com/storage/docs/direct-connectivity)
and under 100 KiB elsewhere. No extra storage permissions were needed.

## How to apply this to a repack

* Keep source order, transfer order, allocation and the conditions for
  using an expert separate. Compare the same set of bytes with the same
  request boundaries in each order. A layer may need several ranges and
  one request may supply many experts.
* Test contiguous runs at several sizes. A large network request can
  feed small independent destinations. A future native reader could
  scatter to permanent host addresses and a bounded pool of pinned GPU
  copy buffers. Mark a weight ready only when all its data has been
  validated and the copy or conversion has finished. The probe currently
  records whole-range completion for host or scratch destinations.
* Preserve capacity for a late demand read. Compare smaller requests near
  the end of a load against the longest outstanding request. For scattered
  misses, [GCS bidirectional reads](https://docs.cloud.google.com/storage/docs/reference/rpc/google.storage.v2#bidireadobjectrequest)
  allow batching multiple ranges and matching out-of-order results by ID.
  The measured gRPC client uses separate reads.
* A synthetic priority set measures scheduling. Actual expert choices
  depend on routing at each layer. Validate a real prompt's misses and
  waits, the first visible answer and later pauses while background
  transfers compete with inference. A zero-spill pack still has these
  dependencies.
