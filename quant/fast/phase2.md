# Direct FMX1 on one G4

20 December 2026 · [Configuration and reproduction](engine.md#streaming-on-2016d) · [Run data](phase2_runs.csv) · [Calls](phase2_calls.csv) · [Layers](phase2_layers.csv)

The [direct Basalt build](../../basalt/src/fmx/) reached **2,865 tok/s at
128K** and **3,026 tok/s at 260K** with DSpark 6 and dynamic vision.
The 20K lookup reached 1,831 tok/s. All three returns after switching
took less than 0.66 s. Mixed decode rose from 79.9 to **82.2 tok/s**.
The GPU still spends more time on fused products than the earlier
restore and product kernels combined.

## What ran

* One `g4-standard-48` Spot guest in `us-central1-b`, booted from
  the 2016d development image. The 600 W RTX PRO 6000 ran SM120 code
  built with CUDA 13.0 and driver 580.196.07. The CPU pool had 23 workers.
* The [certified Iowa archive](../../startup/results/fmx1.md#certified-iowa-archive)
  was the same in both runs. Each layer started with 131
  paired GPU, 121 compact CPU and 132 paired cold experts. The swap stride
  was 16,406,528 bytes and the promotion threshold was 2. All packed runs
  kept the native expert extent sparse and used no SSD expert payload.
* One foreground slot, greedy sampling, thinking off, `--reproducible`,
  FP8 KV, dynamic vision, `--spec 6`, 32 draft experts per stage and
  `--suffix-draft 3`. Kernel 3, four experts per prefill stage and a
  decode tile limit of 16. The 7,959,266,880-byte drafter was checked
  against the native section hash. Timings start after direct Engram
  handoff and a warm-up, except for the separate cold launch.
* `79e8ca4` used the old source adapter. `c252433` moved the same
  implementation into Basalt and exposed the CMake switch. `d1a79e5`
  contains the optimized engine. The run table records executable SHA-256
  and plan hashes. The release executable begins `1bc6af3e819e`.
  The original short workspace was 256 rows. The new one is 1,024.

## Native checks

The direct build (`step0fix`) matched the original (`basefix`) before
optimization. The traced native expert union (`nativefix`) and the final
release (`releasefix`) also agreed. All eight replies, finish reasons and
top-five probability records matched exactly across **808 returned
positions**, including the image answer **Red**. These are the scores
returned by the API. Full vocabulary logits were not captured.

The earlier [20K retrieval change](longctx.md) also occurs with original
MXFP4 weights. Seed 3370006571 supplied the same 20,413-token request
to both engines. The runner compared the request digest and actual
chunk sequence, including the split at a cache boundary. The last
prompt token is reserved for prediction.

| Chunk cap | Actual chunks | Returned positions | Native and FMX1 retrieval | Intermediate FMX1 tok/s |
|---:|---:|---:|---|---:|
| 2,048 | 11 | 5 | Both missed | 962 |
| 4,096 | 6 | 3 | Both found the fact | 1,338 |
| 8,192 | 3 | 3 | Both found the fact | 1,942 |

Within each pair, the answer, finish and top-five probabilities matched
exactly. Compare the `native*` and `bounded*` chunk lists and hashes in
the [run table](phase2_runs.csv). These controls used the compact prefill
implementation before final scheduling changes. The full native union
was too large for this G4. Only these native controls used an unlinked
45,065,134,080-byte reference file. The `disk_bytes` column tracks the
expert hole in the native pack. `process_oracle_scratch_bytes` reports
that separate reference file.

Compute Sanitizer memcheck with full leak checking and synccheck both
reported zero errors on the new kernels. The [compact probe](bench.cu)
checked exact unpacked bytes and tail guards for 1, 6 and 8 experts.
The [product probe](../../basalt/tests/kernels/fmx1_parity.cpp) used
four hot and four cold archive samples. The maximum absolute output
difference against native GPU products was zero for each width from
1 through 6. The compact spill kernel also matched the native CPU
reference on its mixed 1, 2 and 6 row groups.

## One frozen foreground comparison

The [rotating workload](workload/README.md) used seed 973214923, a
131,072-position ceiling and 512 MiB for four parked conversations.
Each build started with fresh cache and placement state. The same
requests ran once per build on guest loopback. Times are milliseconds
to nonblank text or a complete tool call as indicated.

| Call | Clock | `79e8ca4` | `d1a79e5` | Reply |
|---|---|---:|---:|---|
| chat.1 | Tool | 24,431 | 9,136 | Both searched instead of answering |
| chat.2 | Text | 2,062 | 1,466 | Baseline truncated at 512, candidate finished at 476 |
| chat.3 | Text | 2,572 | 1,517 | Candidate also issued a tool call at 2,642 |
| resume.read | Text | 55,550 | 11,141 | Same, correct |
| web.search | Tool | 37,049 | 7,772 | Different query |
| web.open | Tool | 3,834 | 2,259 | Same |
| web.answer | Text | 5,113 | 1,989 | Both used the US-prefixed dollar amount, both flagged |
| resume.return | Text | 721 | 588 | Same, correct |
| edit.read | Tool | 37,647 | 7,955 | Same |
| edit.write | Tool | 2,541 | 2,249 | Same |

Elapsed time fell **184.215 → 55.781 s** (69.7%). Prefill accounted
for 167.77 → 42.61 s. The improvement remained 65.7–75.6% when
omitting any conversation from the totals. Cached token counts matched.
Four replies changed, and the two builds generated 1,021 and 868 tokens.
Both runs retained three content flags. The web check expects
`$100 million`, while both cited answers used `US$100 million`.
The candidate's chat.3 p95 delivery gap rose from 37.6 to 51.0 ms.
Use the fixed-length fixtures to compare decode speed.

## Long histories and memory

The 128K and 260K checks used seed 3370006571 and inserted a vision
request after the first lookup, before the web calls. Both returned
`Red` and recovered the first-page fact on return. Both flagged the
opening chat's search. The initial 260K lookup returned `COMPASS`
where the literal check expects `COMPASS or BeiDou-2`. This was also
present in the earlier [long-context control](longctx.md#serving-gate).

| Read / ceiling | Read seconds | tok/s | Cached on return | Cache restore ms | Return first text ms | Return p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| 20,339 / 131,072 | 11.11 | 1,831 | 20,338 | 1.0 | 588 | 61.5 |
| 128,925 / 131,072 | 44.99 | 2,865 | 128,927 | 8.7 | 534 | 40.5 |
| 260,057 / 262,144 | 85.94 | 3,026 | 260,059 | 14.9 | 656 | 43.8 |

| Run | Free VRAM min MiB | Host available min GiB | Engine HWM GiB | Peak paired bytes lent to prefill |
|---|---:|---:|---:|---:|
| 20K baseline | 1,626 | 8.32 | 164.32 | 0 |
| 20K release | 660 | 5.27 | 165.29 | 2,348,829,696 |
| 128K release | 660 | 5.05 | 165.49 | 2,447,274,752 |
| 260K release | 624 | 4.67 | 165.66 | 2,578,526,976 |

The runner sampled NVML and Linux memory every 10 ms from warm-up
through the last response. Shorter dips can escape sampling. HWM is
the kernel's process high-water mark, including load. The planner can
halve a chunk if the remaining workspace or host margin is insufficient.

## Where time went

The four 192-token cases gave the following engine decode rates. Mixed
throughput divides all 768 generated tokens by total decode time.

| Build | Code | Prose | Reasoning | JSON | Mixed tok/s |
|---|---:|---:|---:|---:|---:|
| Original | 102.0 | 62.8 | 69.0 | 101.7 | 79.9 |
| Release | 102.9 | 63.6 | 71.3 | 109.1 | 82.2 |

The [layer trace](phase2_layers.csv) compares two diagnostic builds on
the same edit slice. Both already have compact GPU unpacking and the
four-stage ring. `aheadprof` restores paired weights into 16 slots.
`pipeprof` adds fused products, two compressed upload banks, projection
events, a promotion stream and CPU1 spillover. Each row below averages
19 full six-row verification passes. The head runs outside the 40 layers.

| Milliseconds per pass | Tiled | Fused |
|---|---:|---:|
| Dense, attention and shared expert | 10.10 | 9.01 |
| Restore and patch | 18.73 | 0 |
| Native routed products | 11.36 | 0 |
| Fused gate/up and activation | 0 | 21.08 |
| Fused down | 0 | 12.99 |
| Cold wait on compute stream | 17.98 | 11.87 |
| Extra CPU1 upload wait and GPU product | 0 | 2.01 |
| CPU tail | 4.97 | 1.82 |
| All layers, including other work | 65.95 | 64.20 |
| Head | 0.89 | 0.88 |

The paired kernels keep rANS state in registers and row fragments in
shared memory, eliminating 300,810,240 bytes of decode scratch. The
two compressed banks together cost 237,321,216 bytes, up from
118,660,608. The last paired packet releases gate/up while down is
still arriving. Eviction and retention took 10.08 and 1.03 ms on the
promotion stream. Waiting for previous promotions on the host took
0.10 ms. Raw cold DMA totaled 43.27 ms per pass and overlapped other
work. The CPU1 spill path handled 1,941 experts across 5,070 rows in
the final fixture run. Their homes and arithmetic stayed fixed.

For prefill, CUDA registered 67,969,318,144 compact bytes beside
86,649,504,512 cold bytes. Registering populated pages had stalled
in Linux long-term pin migration. The speculative loader registers
both bounded ranges before host downloads. The remaining CPU1 packets
use a pinned bounce buffer in compressed form. Compact and paired H2D
reached 56.34 and 56.41 GB/s respectively on the edit trace. Per-call
transfer counters count paired traffic. The separate compact and spill
totals include warm-up.

The first 8,192 rows visited 21 layers. The next 5,946 visited all 40.
Their compute-stream stage waits fell from 325 to 6 ms and from 1,182
to 225 ms respectively, but total layer times rose from 2.34 to 2.55 s
and 3.35 to 3.56 s. Shorter event waits alone do not measure prefill
throughput. The main win came from fewer sweeps of the host tiers.
On the frozen routine paired prompt uploads fell from 2.93 TB to
0.68 TB. The release also sent 0.90 TB of compact prompt data.

The diagnostic edit chose suffixes in 0 of 6 read and 0 of 21 write
windows. DSpark accepted 24/24 and 87/92 draft positions. Decode
remains below target, so the optional wider suffix experiment was
left out. The certified layout and archive were unchanged.

## Cold start

The [cold controller](../../startup/benchmark/cold.py) launched a fresh
Iowa G4 from a disposable boot disk prepared from the 2016d development image
with the release executable and the tracked FMX1 bundle. Its SHA-256 was
`ee73d2d570b9581b3b507b2a685cd2b7fdb1af4b1c777beeb340f2e407f06a1b`.
Disk preparation preceded submission. The timing includes Spot allocation,
boot and all model downloads needed for the first answer. The launcher
kept its original no-draft configuration and dynamic vision.

| Clock | Seconds |
|---|---:|
| VM creation call | 16.82 |
| Guest model-load start to local readiness | 21.35 |
| Of that, engine planning to both expert pools ready | 15.47 |
| Submission to POST | 58.27 |
| POST to first visible text | 3.01 |
| Submission to visible `42` | 61.27 |
| Submission to end of stream | 61.44 |
| Guest model-load start to direct Engram handoff | 181.55 |

CUDA registered the original 86,649,504,512 cold bytes. The supervisor
checked zero expert payload bytes at planning, transfer completion,
readiness and Engram flush. The counting and slicing follow-ups passed.
This launch missed 60 s. The [historical production median](../../startup/results/fmx1.md#final-production-runs)
was 59.77 s across three launches. One prepared dev disk cannot establish
a change in the production distribution.

A separate boot experiment kept the GPU initialized between the first
probe and engine launch. Linux ran out of host memory before readiness.
That trial has no response time. The cause was not isolated and the
experimental boot change was removed. During development, compiling
while the stock model loaded also exhausted host RAM. The serving tests
ran without competing builds. No published image or archive changed.
