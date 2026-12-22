# Native expert residency on a single G4

**Current result.** The [FMX1 trials](fast/results.md) moved entropy decoding to
the GPU, retained direct CPU dots and ran with all routed experts in memory.
Use the [archive guide](fast/README.md) to reproduce them.

## Earlier CPU entropy experiment

**The weights fit. The CPU entropy decoder misses the 30–35 tokens/s target.**
On 20 December 2026 a temporary [Basalt](../BASALT.md) build ran all
15,360 [1214 routed experts](../MODEL.md) from VRAM and anonymous RAM
on one `g4-standard-48`. The fastest bit-exact resident run reported
**6.8 tokens/s**. The same routes with native MXFP4 already in memory
reported **36.7 and 37.5 tokens/s**. That speed reference needed advance
knowledge of the test requests. It cannot serve arbitrary prompts.

[Measured G4 data](results/g4.json) · [CPU preparation](cpu.md) ·
[GPU placement estimate](placement.md) · [Reproduction](live/README.md)

## What fit

| Per layer | GPU experts | GPU GiB | CPU experts | CPU GiB | File experts |
|---|---:|---:|---:|---:|---:|
| [Earlier startup allocator](../startup/results/resident.md) | 101 | 70.74 | 194 | 135.87 | 89 |
| Bit-exact archive | 114 | 79.84 | 270 | 167.42 | 0 |
| Same numerical values with signed zeros merged | 114 | 79.84 | 270 | 162.27 | 0 |

Counts are per layer. Memory columns cover all 40 layers. The earlier
206.61 GiB resident allocation implied about 3.27 bits per weight across
the routed model. That allocation depended on the serving configuration.
The probe instead gave 247.27 GiB to routed experts, left the most popular
4,560 in native GPU form and stored the other 10,800 compressed.

The test used frozen placement, a single text slot, no drafts or vision,
a short prompt workspace, no long-prompt read-ahead ring and ordinary host
memory for the archive. It retained the FP8 KV setting and a 131,072-token
configured limit. We only exercised prompts of 16, 23 and 19 tokens.
The lowest observed available RAM was 2.52 GiB. Free VRAM reached
3,564 MiB in response samples. The exact build had too little spare
RAM for the usual host checkpoint pool and Basalt disabled it.
Allow for peak use between samples. These trials do not validate long
prefills, several clients, changing expert homes or the streaming loader.

## What we verified

* The C4N reconstructed and compared all 32,400 CPU-resident matrices
  from stored layer files in a second process. Regenerating the same
  archive on the G4 matched all [40 SHA-256 digests](results/exact.sha256).
  The full G4 archive measured 179,769,550,336 bytes including its directories.
* The G4 started from a separate sparse copy of part 1 containing the
  GPU experts. All native CPU expert regions were holes. It copied the
  CPU shards into anonymous memory and closed them before serving.
  The probe bypassed the ordinary expert file mapping, read-ahead and
  refill paths. The old tier log still calls those positions `file`.
* After load we evicted these test files from the page cache. Linux
  inotify saw no access or modification on the 40 shards or sparse part 1
  during the requests. mincore found zero cached pages before and after.
  A positive control detected two known reads. These checks complement
  the code paths since memory-mapped reads can bypass inotify. Other VM
  reads continued, including the separate Engram path. Aggregate RAID
  reads ranged from 17 to 29 MiB on the prepared runs.
* Each of 13 runs completed the same greedy arithmetic, counting and
  Python prompts with zero prefix reuse. The stored choices matched
  the native control exactly, including all 39 returned token positions
  and their top-five log probabilities. The engine executed 42 single-token
  routing steps including termination. This checks output parity on a
  short trace. It says little about general quality for lossy candidates.
* The G4 rebuilt its private shards locally from a completely staged
  reference. The prepared runs then loaded those shards from local SSD.
  Their roughly 115 s load excludes provisioning, the original 386 s
  staging pass and preparation. No deployable archive was published.

## Why generation was slow

The table covers the 34 complete intervals in the counting answer. The
API reports 35 predicted tokens including the initial token. The interval
column measures time between corresponding layer-zero entries. Host
and GPU clocks cover overlapping work and must not be added.

| Variant | API tokens/s | ms per interval | CPU dispatch through join, ms | GPU routed work, ms | GPU wait for CPU, ms |
|---|---:|---:|---:|---:|---:|
| Native active set, two passes | 36.7–37.5 | 27.5–28.1 | 19.6–20.3 | 2.05–2.06 | 16.7–17.3 |
| Worker expansion, two passes | 5.6 | 184.8 | 176.7–176.8 | 2.02–2.03 | 173.8–174.0 |
| Aligned with small tail jobs, two passes | 3.6–3.8 | 272.9–284.4 | 265.0–276.3 | 1.92–1.98 | 262.2–273.6 |
| Even 16-row jobs, one pass | 6.8 | 152.7 | 144.7 | 1.99 | 141.9 |

**Decompression dominates the CPU.** The active-set control preloaded
the 2,816 distinct CPU experts touched by the whole test, about 49.31 GiB.
It would abort on any other CPU route. The same 5,926 CPU decode selections
ran in the same order in every instrumented trial. The native pool ran at
136–140 GB/s of equivalent expert bytes. The unaligned compressed pool
managed 15.4 GB/s, the even split 19.0 GB/s. These are native bytes divided
by batch time, independent of actual DRAM traffic.

Reconstruction accounted for 96–97% of elapsed time summed across active
row tasks. A separate three-second Linux software profile attributed 9,393
of 10,746 user-mode samples to the decoder. Of those, 8,577 fell in the
vector table lookup, state update and variable refill region. Hardware
performance counters were unavailable. Sampling cannot assign stall cycles
to individual instructions. The two measurements use different denominators
because software samples also include polling and other code.

**Task boundaries made the penalty worse.** Basalt assigns individual rows
while the decoder reconstructs groups of 16. Boundary overlap produced
23.6% excess restored bytes. Aligning the boundaries eliminated duplication,
but the existing small-tail policy could leave one large down task and many
very small ones. With four CPU experts it averaged about nine simultaneous
row tasks and took 9.61 ms at the median in the first aligned trial. Equal
tile counts brought that to 22.6 tasks and 3.98 ms. The native control
took 0.55 ms. Even partitioning helps, yet the remaining gap is large.

**Prefill has a related bottleneck.** Across three prompts the CPU spent
12.0 s filling transfer buffers with the original eight-reader schedule,
3.9–4.3 s with tile parallelism and 1.17–1.18 s copying native RAM.
Host-to-device copies took about 1.20 s in all three cases. GPU expert
compute events totaled 0.09–0.10 s. These timers overlap. The original
file-backed control's 6.8 tokens/s is cache-dependent and unsuitable as
a native compute baseline.

## What to do with the result

Keep CPU work close to a normal AVX-512 MXFP4 dot. Use the big machine
to generate alternative layouts and test a different allocation of
decompression work on Blackwell. The [placement study](placement.md)
gives the size tradeoffs, a paired-symbol experiment and the GPU speed
needed to make this worthwhile. Keep promotion to the main runtime
conditional on resident operation, parity and actual 30–35 tokens/s.

Run `quant/check` from the repository root for offline checks. With the
private capture available, `quant/check /path/to/capture` verifies all
input hashes, reproduces both reports and the placement estimates, reruns
the paired-symbol sweep and checks the entropy tables. The portable
tests require Python 3.9+, Requests and C++20.
With NumPy installed, the check also exercises trace-based placement.
No cloud calls occur.
