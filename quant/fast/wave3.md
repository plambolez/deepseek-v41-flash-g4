# Row-aligned MXFP4 on one G4

20 December 2026 · [Reproduce](engine.md#streaming-on-2016d) · [Runs](wave3_runs.csv) · [Calls](wave3_calls.csv) · [Layer means](wave3_layers.csv)

From post-merge `07b5f49` to `714fd23`, pooled **plain decode rose
45.8 → 50.8 tok/s** and **mixed decode rose 82.1 → 86.0 tok/s**.
The largest gain in the frozen draw was on the 108-token edit tool call,
92.5 → 107.9 tok/s. JSON was slightly slower. These are single runs on one `g4-standard-48` Spot guest
in Iowa with a 600 W RTX PRO 6000, CUDA 13.0, SM120 and 23 CPU workers.

## Paired decode measurements

One foreground slot, greedy sampling, thinking off, FP8 KV, dynamic
vision, 131,072 context, `--reproducible`. Each of the four fixtures
generated 192 tokens. Pool generated tokens over total decode time.
The control used the original 2016d layout and DSpark 6. The release
used the row layout and DSpark 8. Both used `--suffix-draft 3`, 32
draft experts, kernel 3, stage 4, tile 16 and 1,024 short prompt rows.
Plain trials disabled drafting and omitted the tile. Timing followed
direct Engram handoff and a warm-up. No layer or route tracing ran in
the final pair. The [historical 82.2](phase2.md) used an earlier build.

| Fixture | Plain tok/s | Drafted tok/s | Drafted p95 delivery gap, ms |
|---|---:|---:|---:|
| Code | 47.1 → 52.9 | 103.6 → 111.0 | 50.1 → 43.6 |
| Prose | 46.4 → 53.6 | 63.8 → 66.8 | 35.1 → 30.9 |
| Reasoning | 45.3 → 50.6 | 71.1 → 76.9 | 42.2 → 39.5 |
| JSON | 44.3 → 46.9 | 106.8 → 104.9 | 55.4 → 56.9 |

Both the eight-row release (`fixrow`) and plain run (`plainrow`) matched the native MXFP4 union
(`oracle8`) exactly on all **808 positions**, including `Red`, reply,
finish and returned top-five probability records. The union used original
weights and the same CPU/GPU arithmetic assignments as the new archive.
The API does not expose full vocabulary logits. On the published packet
sample the [product test](../../basalt/tests/kernels/fmx1_parity.cpp)
had zero changed floats and zero maximum absolute error for widths 1–16
using bounded launch groups. CPU1 GPU products matched native CPU.
[Unpacking](bench.cu) passed byte checks and tail guards at 1, 6 and 8
experts. Compute Sanitizer memcheck with full leak checking and synccheck
each found zero errors on both probes. The C++ spec suite, attention
index, MQA, attention output, ops parity, `quant/check` and `startup/check` passed.

## Frozen foreground workload

The [switched workload](workload/README.md) used seed `973214923` and
512 MiB of conversation cache. Both builds used plan SHA-256
`1226cf10cea72ca9ce961d00bde7f4c765718062217868ad4070e3e60bffe80c`.
Times below measure first visible text or a complete tool call on guest loopback.

| Call | Clock | Before ms | After ms | Outcome |
|---|---|---:|---:|---|
| chat.1 | Tool | 8,746 | 8,650 | Both searched when text was expected |
| chat.2 | Text | 1,450 | 1,417 | Both finished, 476 → 415 generated tokens |
| chat.3 | Text | 1,502 | 1,515 | Same reply, both also called a tool at 2,647 → 2,659 ms |
| resume.read | Text | 10,672 | 10,815 | Same, correct |
| web.search | Tool | 7,788 | 7,860 | Same |
| web.open | Tool | 2,260 | 2,259 | Same |
| web.answer | Text | 1,997 | 2,012 | Both used the US-prefixed dollar amount and failed the literal check |
| resume.return | Text | 586 | 585 | Same, correct |
| edit.read | Tool | 7,898 | 8,114 | Same |
| edit.write | Tool | 2,273 | 2,115 | Same, p95 delivery 67.9 → 65.3 ms |

Total time was **55.057 → 53.909 s**. Two replies changed. The builds
generated 868 and 795 tokens and had the same three content flags.
Prefill increased 41.67 → 42.06 s. Omitting chat reverses the overall
2.1% time saving to a 0.4% loss. Use fixed-length decode for speed claims.

## Context and memory

The longer histories used seed `3370006571` with vision between the
lookup and return. Both answered `Red` and passed the return check.
Every row includes the minimum available memory over the serving run,
including conversation switches. No guest swap was enabled.

| Read / ceiling | Prefill tok/s | Cached on return | Restore ms | First text ms | Return p95 ms | Host GiB | GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20,339 / 131,072 | 1,886 | 20,338 | 1.0 | 585 | 52.1 | 3.55 | 661.75 |
| 128,925 / 131,072 | 2,835 | 128,927 | 7.4 | 542 | 38.1 | 3.25 | 669.75 |
| 260,057 / 262,144 | 3,017 | 260,059 | 14.9 | 660 | 41.9 | 3.02 | 659.75 |

The 260K run peaked at 179,281,883,136 bytes of engine RSS. Host
headroom reached 3,238,916,096 bytes, just over the 3 GiB goal. The
corresponding [earlier run](phase2.md#long-histories-and-memory) had
4.67 GiB available. Both long runs flagged the opening search. The
first 260K lookup again returned `COMPASS` where the literal check
expects `COMPASS or BeiDou-2`. The 128K lookup passed. Long-read rates
include the engine's existing distant-token layer skipping.

## Kernel selection

[All 1–8 row samples](wave3_bakeoff.csv) use five warm-ups and 40 timed
CUDA iterations per shape. The disposable candidates rotated over eight
pinned experts. The native timing used a fixed group, so small native
groups can benefit from L2. The table shows six rows, one expert with
six entries or eight experts with fifteen entries. All candidates matched
native grouped products. The separate two-layer size and round-trip
probe covered all 768 experts of layers 0 and 39.

| Encoding | Sample bits/weight | 1 expert µs | 8 experts µs |
|---|---:|---:|---:|
| Original paired 1,024 | 3.67323 | 301.55 | 391.25 |
| Literal codes, one scale flag with exceptions | 4.03228 | 43.06 | 93.29 |
| Row 160 / 144 | 3.69350 | 64.14 | 210.43 |
| Row 320 / 288 | 3.67033 | 99.26 | 222.91 |
| Row 640 / 576 | 3.65875 | 177.06 | 295.40 |

At the same device budget literal codes fit about 120 full slots per
layer. The remaining 264 experts per layer would require about 175 GiB
of host RAM at that density, before runtime allocations. Keeping a
smaller encoding on the host would also complicate direct swaps.
The selected packet keeps 131. Each eight-warp CTA now
processes eight complete gate/up rows or sixteen down rows. That gives
576 and 320 CTAs per expert, respectively. The old down projection
launched 40. Two literal bytes in each terminal state and variable-length
high bits brought the row sample down from 3.821 to 3.694 bits/weight.

The SM120a FP4 MMA probe decomposed Q8 into four exact base-four
digits. Both projections matched at 6, 8, 12 and 16 rows. Eight-expert
gate/up plus down took 93.1, 85.4, 185.0 and 185.2 µs respectively,
with weights and activations already laid out. Those times exclude
unpacking, activation conversion and SwiGLU. The release uses DP4A
to consume the compressed stream directly and preserve native order.

## Archive

Use the [matched loader and publisher](../../startup/loader/README.md#publish-on-c4n)
and [object inventory](wave3_objects.csv). The [earlier uniform archive](../../startup/results/fmx1.md#certified-iowa-archive)
and this row archive have separate indexes. Use `DS41_FMX_INDEX` with
your own row index URI and generation.

The historical index SHA-256 was `c4787dd5cc73c012afaf0b18d0cb0a27602455b08547ae84d7627dca09c77e8b`.
On `c4n-standard-192` Spot, verified fetch took 19.47 s, packing and
checking 15,360 experts 132.73 s, upload 106.12 s and SHA-256 readback
71.98 s. All 81 objects (264,557,019,884 bytes) verified before the
create-only index was published. The offline sign plane accounts for
4,900,153,836 bytes. It makes both signs of zero reversible. Serving
treats both as zero and never loads that object. CPU1 keeps both signs.

The full paired tier takes **3.69342 bits/weight** including packet
alignment. Each layer starts with **131 GPU / 145 compact CPU / 108
cold DMA**. The [planner](plan.py) includes the 16,406,528-byte swap
stride, page alignment and both upload banks. At 56 GB/s PCIe and
168 GB/s CPU, a private trace replay put 108 and 112 cold within
0.04 ms of each other per mixed pass. The edit trace favored fewer
cold slots. At 96 the projected 260K host margin was only 2.6 GiB.
The 108 split balanced these workloads with a larger margin. Those
predictions use sampled packet sizes and a simplified overlap model.

| Allocation | Bytes |
|---|---:|
| Host homes including padding | 174,357,034,496 |
| GPU homes including padding | 85,977,705,216 |
| Two six-slot upload banks | 225,607,680 |
| Registered compact prefix | 83,722,174,464 |
| Registered cold slab | 70,896,645,632 |

Together the two registration requests are 2,560 bytes under 144 GiB,
exactly 144 GiB with the final page. The loader distributes the pinned
CPU1 prefix by rank across all layers. All packed runs verified an empty
native expert extent. A CPU1 upload uses resident RAM and no disk.

## Where time goes

[Layer means](wave3_layers.csv) use a diagnostic binary. The edit slice
(`spreadedit`) supplied six six-row and eight eight-row passes after
warm-up. The fixture suite (`spreadfix`) supplied 47 six-row passes.
The [earlier six-row study](phase2.md) used 19 passes and different
draft choices. Overlapping streams cannot be summed as sequential work.

| Milliseconds per pass | Earlier edit 6 | Row edit 6 | Row edit 8 | Row fixtures 6 |
|---|---:|---:|---:|---:|
| Dense, attention and shared expert | 9.01 | 9.48 | 9.28 | 8.52 |
| Fused gate/up and activation | 21.08 | 12.32 | 15.50 | 11.34 |
| Fused down | 12.99 | 6.65 | 8.19 | 6.26 |
| Exposed cold wait | 11.87 | 11.65 | 15.92 | 4.10 |
| Extra CPU1 upload wait and GPU product | 2.01 | 8.45 | 11.07 | 11.07 |
| CPU tail | 1.82 | 4.66 | 4.93 | 8.13 |
| All 40 layers | 64.20 | 58.02 | 70.63 | 51.28 |
| Head | 0.88 | 0.88 | 0.88 | 0.88 |

Fused math fell from 34.07 to 18.97 ms on edit 6. More time now goes
to the host and the link. Raw cold DMA fell from 43.27 to 30.56 ms.
Eviction took 8.08 ms on its own stream with only 0.08 ms waiting for
prior promotions. Lowering the threshold from 2 to 1.6 raised edit 8
eviction from 8.44 to 12.25 ms for a marginal edit gain and slightly
slower mixed decode. Keep asynchronous swaps at 2.

## Probes left out of the release

* **Pre-attention prefetch.** A disposable build evaluated the router
  on the pre-attention residual, chose one cold candidate by margin
  over the sixth route and copied a 10 MiB prefix while waiting for
  definitive IDs. Only a pointer match could reuse the prefix. The
  edit routes matched byte for byte and the 808 positions were exact.
  On edit 8 it hit 224/301 times, reducing cold wait 15.50 → 13.02 ms
  and layer time 70.44 → 68.90 ms. CPU tail grew 5.48 → 7.07 ms.
  On fixture 6 it hit 663/1,480 times. Mixed throughput was 83.22 →
  83.13 tok/s. These diagnostics preceded the rank-based pinning change.
* **Wider and adaptive drafting.** The release's `edit.write` draft
  log agrees with the API on 95/99 accepted positions over 18 windows.
  Two pure suffix windows matched 11/11. In the flushed edit diagnostic
  they matched 20/26 in four of 19 windows. DSpark supplies at most five
  neural positions and suffixes can also extend those. An isolated
  16-row build accepted a 15-token suffix and passed attention and ops
  checks. Edit throughput fell to 89.4 tok/s, p95 reached 86.3 ms and
  mixed was 82.4. The measured-cost 8-row trial reached 84.3 mixed
  versus 83.4 in the traced fixed trial. Prose and reasoning p95 rose
  from 31.6/41.4 to 32.7/42.7 ms. Keep reproducible 8-row verification.
* **Compact CPU retention.** Retaining a partial CPU1 packet in a
  displaced GPU slot reduced CPU work but increased cold transfers.
  The two staging variants reached 80.9 and 79.9 mixed tok/s. Neither
  the new mapping nor the extra device reads are in the release.

The first attempt to return from the isolated 16-row build reused
stale CUDA objects and produced nonfinite values in both prediction
controls. Those runs were discarded. Rebuilding the eight-row
attention code restored exact parity. The final executable was built
from the committed source in an empty build directory.

## Cold start

**Failed before readiness.** The fresh, no-draft launch from a separate
2016d development disk used the published row index, the release engine
and the matching `714fd23` bundle. Creation returned after 17.64 s.
SSH became available at 61.44 s. The guest had already lost Basalt to
the Linux OOM killer at 29.53 s of uptime. There was no POST, visible
answer or direct Engram handoff. The planning check found zero expert
bytes on disk. This run cannot establish the under-60-second goal.

The kernel reported 2,015,745 dirty pages (7.69 GiB) as host weights
filled. Dense and vision writes had finished at uptime 14.09 s, before
expert streaming started at 16.16 s. These timestamps suggest writeback
pressure but do not identify the owner of every dirty page. After the
failure the [supervisor](../../startup/loader/fmx_guest.py) was changed
to flush the second file after releasing the dense read marker and
before starting the background Engram download for row archives.
Offline tests cover ordering, errors and unchanged 2016d behavior.
That intermediate safeguard was only checked offline. The
[later cold trials](../../startup/results/row.md) tested bounded
writeback and overlapped registration with the same row index.
