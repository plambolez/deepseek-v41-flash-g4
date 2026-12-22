# Shared downloader measurements

[Cases in order](2026-12-20/download.json) · [Usage](../../cloud/ds41_download/README.md) · [Earlier G4 transport trials](transport.md)

These are same-region reads on C4N and N4D Spot VMs, with fresh destinations.
Repeated ranges can benefit from caching. No CUDA, provisioning or inference
is in the timings. Use these results to choose controls for a G4 trial.
The [G4 allocation tests](transport.md#the-destination-can-dominate-the-comparison)
and [G4 memory comparison](transport.md#a-tighter-archive-budget) determine
which host-side techniques can fit. See the [real engine](resident.md)
for the separate cost of the old expert spill gate.

## Integrity budget

On a C4N with 192 vCPUs and four NUMA nodes, the 268.95 GiB 1214 expert
section reached a private tmpfs in 19.20 s. Producing the trusted reference
took the total to 190.42 s. This one-time certification includes a canonical
serial SHA-256 and per-layer digests. The extra 171.2 s was verification
and reference work. The SDK was also compiling. The later quiet comparison
used 40 layer tasks with six readers each, a writable tmpfs mapping with
`huge=within_size`, NUMA first touch and optional checks against that
reference. See [CPU preparation](../../quant/cpu.md#where-the-compute-helped)
for the separate placement evidence. The timing here cannot isolate NUMA.

| Full fetch | Wall time including Python startup | CPU seconds |
|---|---:|---:|
| libcurl, 64 MiB, checks off | 14.65 / 17.75 s | 317 / 326 |
| libcurl, 64 MiB, layer SHA-256 | 19.68 / 24.69 s | 477 / 494 |
| gRPC, 128 MiB, checks off | 21.51 s | 1,089 |

The libcurl order was off, on, on, off. Both checked runs exceeded
the 1–2% budget. Even the faster checked run took 10.9% longer than the
slower unchecked one. Comparing the pair means gives about 165 extra
CPU-seconds for the full section. Keep payload hashing off during startup.
Checking the 40 cached layers separately on an idle machine took 4.21 s. With a
concurrent SDK build, a cache check took 9.77 s and a fresh checked
fetch took 26.97 s. A separate C4N fetched and checked the same layers in
19.47 s. These three times start after setup. The offline check rejected
an altered byte.
Deleting just one layer caused only that layer to be fetched again.
On N4D, fetching two layers took 1.37 s after setup and the separate
two-layer check took 3.60 s. Parallel layer checks still need enough
independent layers to spread the work. Defer them until the CPU is free
or verify offline once when preparing a trusted artifact.

## Real socket path on the matched CPU

N4D-standard-48 exposed the same EPYC 9B45 and 24 cores with SMT as
the [G4](../../G4.md). For each case a fresh sidecar served 3,072 reads
of 8 MiB from offset 32 GiB of the expert section. A C++ harness used
Basalt's `range_read` on a shared atomic cursor and a fresh 24 GiB tmpfs
mapping. The clock runs from worker launch to join. Child CPU seconds
include both processes. Each result passed the [block check](../loader/native/README.md)
after timing. The readiness file already existed. There was no spill.

| 96 workers | Socket time | Child CPU seconds |
|---|---:|---:|
| Python control | 3.09 s | 103 |
| libcurl with a new response allocation per request | 3.81 / 3.94 s | 53 / 54 |
| libcurl reusing receive slots | 2.56 / 2.63 s | 63 / 60 |
| gRPC reusing receive slots | 3.60 s | 91 |

A libcurl run with 48 reusable slots took 4.46 s and 45 CPU-seconds.
At 128 slots it finished in 2.41 s at an extra 256 MiB of potential
slot capacity over 96. Keep 96 as the starting point. Reuse improved
elapsed time, while the native path saved CPU relative to Python.
Fetching both parts' metadata and headers serially took 150–194 ms.
Two parallel sessions reusing their metadata connections took 91–99 ms.
This saves about 64 ms at the median. It cannot explain multi-second
delays on subsequent individual GETs.

On the Unix socket, switching to blocking sends with a 30 s
`SO_SNDTIMEO` took 2.42 s, requesting a 1 MiB `SO_SNDBUF` took 2.53 s
and combining them took 2.45 s. The unmodified controls were 2.73 and
2.50 s. CPU time was 61–62 s for the controls and 62, 65 and 67 s for
the variants. The larger buffer cut mean send time but increased CPU
work. Keep the existing timeout and buffer defaults.

## Mapped files on N4D

The CLI read 48 GiB starting 32 GiB into the expert section. It gave the
first 12 GiB priority with an 8 MiB request cap, filled a fresh mapped
tmpfs file, and performed no payload hashing. The table shows wall time
through process exit. Repeat calls skipped all 48 GiB. Three 4 KiB
samples at the start, priority boundary and tail matched direct reads.

| Backend | Readers | Other requests | Wall time | CPU seconds |
|---|---:|---:|---:|---:|
| libcurl, opening and closing controls | 96 | 64 MiB | 3.76 / 4.77 s | 83 / 76 |
| gRPC | 96 | 128 MiB | 5.25 s | 103 |
| libcurl | 48 | 64 MiB | 5.81 s | 62 |
| libcurl | 96 | 128 MiB | 3.61 s | 78 |
| libcurl | 96 | 32 MiB | 3.58 s | 76 |

The 32 and 128 MiB cases differed by only 31 ms, far less than the
variation between identical controls. Keep 64 MiB for general libcurl
bulk reads and tune required spans separately. The destination,
request plan and sample size differ from the socket test.

## What Titanium leaves to the guest

Google documents [G4 Titanium offloads](https://cloud.google.com/blog/products/compute/introducing-g4-vm-with-nvidia-rtx-pro-6000)
and [physical NIC management](https://docs.cloud.google.com/docs/compute-area/network-overview).
The guest uses gVNIC and ordinary sockets. No direct Titanium API was
used or isolated in these trials. On N4D, `ethtool -l` showed
16 active RX and TX queues at the advertised maximum. `ethtool -k` reported
checksum, segmentation and generic receive offloads active, and hardware
TLS fixed off for RX and TX. That result applies to this guest driver.
Check the G4 with `ethtool -k` before assuming TLS acceleration.
Network checksums do not verify cached model bytes.
[Google API endpoints](https://docs.cloud.google.com/vpc/docs/mtu) lack
jumbo-frame support on the Google Front End path. Changing a project's
MTU for that client has no demonstrated benefit here.

Compare `ethtool -S`, `/proc/net/softnet_stat`, `/proc/softirqs` and
`/proc/stat` before and after the same transfer. In the first four runs
over 99% of NET_RX events landed on CPUs 0–15. All queues received data.
The driver used 20 µs receive and 50 µs transmit coalescing. Changing
only RX in order 20, 60, 100, 100, 60, 20 µs cut NET_RX events from
1.63–1.65 million to 0.73–0.76 million at 100 µs. Softirq time fell
from 13.5–14.2 to 11.7–11.9 CPU-seconds. The 100 µs runs took
2.65 and 3.38 s against 2.69 and 3.17 s at default. Driver buffer
allocation failures were nonzero but the RX and softnet drop counters
did not grow. Leave the guest settings alone absent observed packet
loss or a reproducible CPU bottleneck. The VM was restored to 20 µs.

Restricting both processes to one allowed sibling per core (`phys`) gave
2.75 and 2.82 s at 41 CPU-seconds against unrestricted 2.82 and 2.74 s
at 58–60 CPU-seconds. SMT shares physical execution resources. This
doesn't guarantee spare inference capacity. Applying it just to the sidecar
(`side`) took 2.70 and 2.71 s at 49 CPU-seconds. Using the opposite sibling
(`side2`) gave 2.76 and 2.59 s. Restricting it to the first 16 receive CPUs
(`sideRX`) took 3.32 and 3.87 s. Avoid pinning workers to that busy set.
These trials changed process affinity only. IRQ routing stayed untouched.
Use the [optional affinity control](../loader/diagnosis.md#confirm-in-the-engine)
in a G4 comparison under real CPU contention before adopting it.

## Foreground Engram while loading

Run the same 96-reader libcurl test with sidecar-only physical affinity.
Concurrently send the real Engram page handler 12 batches of 64 scattered
4 KiB pages per case, 45 ms apart after each reply, using separate
connections and fresh page offsets across cases. Check sampled replies
against direct reads. Some batches finish after the bulk run. Compare
initial and later batches separately. These offsets are synthetic.

| Foreground | First batch, ms | Median of later batches, ms | Bulk, s |
|---|---:|---:|---:|
| libcurl ×32 | 377 / 356 | 317 / 272 | 2.71 / 2.60 |
| libcurl ×64 | 468 / 204 | 240 / 220 | 3.15 / 3.43 |
| gRPC ×32 | 376 / 544 | 285 / 246 | 2.60 / 2.69 |
| gRPC ×64 | 516 / 441 | 260 / 265 | 2.60 / 2.57 |

Reusing the same offsets in earlier controls gave gRPC ×32 later-batch
medians of 98–100 ms. That apparent advantage shrank on fresh offsets.
The earlier cases also differed in affinity and some coalescing settings,
so caching alone cannot be credited. At fresh offsets libcurl ×64 improved
later page batches but slowed bulk delivery in both runs. Keep 32 as
the foreground starting point. Measure real prompt misses and stalls
before switching clients or increasing width. A separate
Linux smoke test used unaligned spans and direct writes to a sparse
temporary file, preserved adjacent sentinels, staged an empty expert
complement and served matching remote and local Engram pages. It measures
correctness only. The [full NVMe trial](transport.md#what-fits-when-experts-occupy-ram)
remains the relevant evidence for G4 storage.
