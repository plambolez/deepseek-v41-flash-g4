# G4 results for native MXFP4 expert residency

20 December 2026 · [Aggregates](../results/fast.json) · [Archive](README.md) ·
[Engine](engine.md) · [Earlier experiment](../README.md)

**For a two-tier deployment, use paired symbols, compact host dots and signed-zero
normalization on the GPU.** It ran six-row DSpark and dynamic vision together
with 2,470 MiB of free VRAM sampled after the image response. It averaged
71.7 tokens/s across four generation tasks. If preserving the zero sign itself
is a requirement, the dense CPU variant retained every weight bit and reached
71.7 tokens/s on the same task set, with less device headroom.

**When host capacity matters, the adaptive three-tier experiment is the stronger
candidate.** It reached 74.7 tokens/s with 9.33 GiB minimum available RAM sampled
after the four text responses. It trades device memory and bidirectional transfers
for host capacity. The task mix matters. Much of its gain came from structured
output after three other requests. Treat it as experimental until tested across
more request orders and longer sessions.

## What to skip on the next pass

These conclusions apply to the pinned 1214 checkpoint and this G4. Revisit
them when the relevant workload, memory constraint or implementation changes.

| Path | Evidence and decision |
|---|---|
| Four weights per GPU symbol | Keep paired symbols. With 1,024-block groups, 10-bit tables and eight warps, four weights halved entropy transitions but took longer at every tested batch size. Six experts took 390 µs versus 272 µs paired. The C4N size sample also grew from 3.790 to 3.807 bits per weight. |
| Separate symbol tables per matrix | Keep shared tables. On the full scan, conditioning FP4 codes on exponent gave 3.792766 bits per weight globally and 3.791031 with 46,080 separate matrix distributions. That saves only **112.45 MiB** in ideal payload before tables and indexing. This estimate covers the exponent-only model. Richer block contexts already paid off in the [earlier study](../cpu.md). |
| Dense base-6/7 CPU packets | Reserve for cold experts when every zero sign must survive. Across all experts these saved 3.03% versus compact CPU storage. The 24-thread single-input replay reached 92.8 GB/s versus 131.1 native during network activity. Both six-row layouts averaged 71.7 tokens/s, but the dense-tail run left 594 MiB free versus 2,472 MiB for merged zeros. Placement also differed. |
| Copying through a pinned buffer on each cold hit | Prefer direct `cudaHostRegister` where available. With 23 synthetic readers the extra single-thread host copy raised median end-to-end H2D time from 296 µs to 5.65 ms per expert. Keep staging as a fallback. |
| Static placement fitted to three prompts | Keep the shipped ranking. Allowing up to 32 swaps per layer reduced modeled training time in every fold but worsened held-out Python, prose and reasoning. Only structured output improved. The offline replay used 130 GPU homes per layer and a 167.9 GiB host budget. |
| Earlier adaptive promotion | Keep the score advantage at 2. Lowering it to 1.3 increased evictions from 29.13 to 43.24 GiB and yielded 74.2 versus 74.7 tokens/s. The small speed difference does not establish a regression. |

## Next priorities

1. [Stream FMX1 into its final allocations](../../startup/loader/README.md#integrating-the-next-archive)
   with the `1b2dead` downloader. Verify zero expert SSD payload and measure
   time from prompt submission to first visible text, including provisioning and Engram waits.
2. Validate real long prefills, retrieval, prefix reuse and client switches.
   Track peak host and device memory, first-token latency and p95 delivery gaps.
3. Use those traces to measure how CPU work, PCIe transfers and GPU restoration overlap.
   Try dynamic dispatch only where it reduces exposed waits. Recheck rounding
   if an expert changes execution processor. Tune Zen 5 dots if CPU work still dominates.
4. Reserve suffix tuning for workloads with repeated text, such as code edits.
   The guest already defaulted to `--suffix-draft 3`. Only one of 275 logged
   verification windows in `swap06` used prompt lookup.

## Generation

| Configuration | Python | Prose | Reasoning | Structured | Combined | Min free GPU MiB |
|---|---:|---:|---:|---:|---:|---:|
| Native active set, plain | 58.1 | 54.4 | 49.4 | 40.3 | 49.6 | 3,968 |
| Exact paired, plain | 47.5 | 47.2 | 45.1 | 40.0 | 44.7 | 2,878 |
| Exact paired, DSpark 3 | 80.5 | 59.8 | 61.8 | 59.2 | 64.3 | 290 |
| Exact with dense CPU tail, DSpark 6 | 97.2 | 60.9 | 64.1 | 74.4 | 71.7 | 594 |
| Native active set, DSpark 6, 131 on GPU | 100.6 | 65.4 | 64.4 | 71.5 | 73.1 | 380 |
| Merge zeros, DSpark 6 | 98.1 | 59.7 | 64.3 | 75.1 | 71.7 | 2,472 |
| Cold DMA, DSpark 6 | 91.4 | 55.0 | 58.1 | 66.2 | 65.1 | 2,198 |
| Cold DMA with swaps, DSpark 6 | 93.6 | 57.7 | 65.0 | 98.9 | 74.7 | 1,412 |
| Earlier promotion, DSpark 6 | 93.6 | 56.9 | 64.8 | 97.9 | 74.2 | 1,412 |

Rates are engine-reported decode tokens/s. Combined divides 768 predictions by
the sum of decode seconds over the four 192-token requests. It excludes prefill,
loading and the three short parity fixtures. All four outputs hit the cap.
The native active-set controls required advance knowledge of the routes and
refused unseen experts. They cannot serve arbitrary prompts.

One Iowa `g4-standard-48` Spot VM ran the v3 development image,
driver 580.196.07, CUDA 13.0 and an RTX PRO 6000 Blackwell Server Edition.
One loopback client used a single active slot, greedy sampling, no thinking,
FP8 KV, a 131,072-position ceiling, no prefix reuse, and returned top-five
log probabilities. The prompt order was arithmetic, counting, Python slicing,
coding, prose, reasoning and structured output. See [the prompts](run.py).
Six-row trials used fixed verification costs (`--reproducible`), 32 draft experts
per stage and up to five drafts. Three-row drafting used the measured-cost policy.
Dynamic vision was enabled for signed-zero and cold runs. Workspace settings were
256-token chunks, 12-token step cutoff and four prefill experts (eight for plain).
The cold, dense and two-tier configurations differ in placement and sometimes
prefill rounding, so they can produce different text.

The speedups have a delivery cost. Plain p95 gaps between token deliveries were
22.7–27.3 ms across these cases. The merged six-row run showed 36.1–80.9 ms,
with tokens arriving in bursts. The adaptive six-row run showed 38.4–60.0 ms.
The dense CPU variant also read an actual 1,017-token programming prompt in 5.88 s
and generated 512 tokens at 78.4 tokens/s. No 128K prefill or multi-client soak
was attempted. One run per configuration cannot establish a stable speed ranking
when differences are small. The 50 plain and 80 speculative targets remain open
for the combined workload.

## Quality and residency

The archive builder independently checked all codes and exponents, allowing only
8 → 0 for explicitly normalized FP4 nibbles. Paired compression is lossless in
both modes with respect to numerical values. The CUDA check also compared every
GPU reconstruction with scalar decode for the dense, signed-zero and fixed cold
trials, including all 5,280 DMA experts in the last one.

* Plain paired versus native at identical placement matched 807/807 returned
  positions, all seven answers, finish reasons and all top-five probability rows.
* Signed-zero six-row versus native six-row matched the same 807/807 positions
  with fixed verification costs. The merged trial additionally answered
  `Red` for the synthetic 384 × 384 red image.
* Cold six-row versus its own native control and adaptive versus fixed cold both
  matched 808/808 including the image. Native weights assigned to GPU execution
  exceeded VRAM in this last control. The control kept excess bytes in RAM and
  uploaded them as needed, making it unsuitable for a speed claim.

The checks establish exact equality on the tested positions. General quality needs a broader evaluation.
Plain and drafted text differed on prose and reasoning. CPU and GPU activation
rounding and different window shapes can change logits. The matching controls
isolate the codec. They do not prove equivalence across execution configurations.

All resident requests used a full, preloaded expert pool. Both archive tiers and
the native expert range had zero cached pages before and after the requests, and
inotify observed no archive reads or writes during them. The original weights
were still on disk for native controls. Engram, the vision projector and other I/O
remain separate. Samples cannot rule out every intervening access or allocation
peak. These measurements do not include end-to-end cold startup.

## Offline preparation

| Stored layout | Host GiB | GPU GiB |
|---|---:|---:|
| 131 GPU, 253 compact CPU per layer | 168.127 | 81.834 |
| 130 GPU, 1,320 dense CPU experts total, others compact | 168.125 | 81.148 |
| 131 GPU with signed zeros merged, 253 compact CPU | 168.127 | 79.306 |
| 131 GPU, 121 compact CPU, 132 compressed cold CPU | 160.300 | 79.306 |

Numbers include shard directories before swap padding. They exclude the separate
small decoder table and runtime workspaces. The cold tier saves 7.83 GiB
of host storage. Its experts always compute on the GPU. The adaptive version
padded host slots by 825 MiB and GPU slots by 783 MiB to support variable-length
payloads. Slot capacity was 16,406,528 bytes, larger experts stayed fixed.

On the 192-vCPU C4N, the shared reader loaded and checked 40 pinned layer hashes
in 21.13 seconds. A full bit-exact build and check took 106.17 seconds in tmpfs,
including some contention from the layout sweep. Both G4 and C4N builds agreed
on all 80 shard sizes and five sampled hashes (tables and both tiers of layers
0 and 39). The 22-layout sweep checked 320 held-out GPU-ranked experts per layout
in 28.1 seconds total. The complete three-format cost catalog took 64.52 seconds.
Generating on the G4 from local SSD took 373 seconds for the first build while
staging Engram. That is a development procedure. Do the work offline for serving.

The paired 1,024-block, 10-bit table, eight-warp layout restored one
through six experts in 109, 124, 152, 162, 193 and 272 µs at the median.
The best six-expert case in the second sweep used 640 blocks and reached
533 GB/s. The 1,024-block candidate left more device memory at similar modeled
token latency.

## PCIe and promotion

The shell reported 23,738,687,488 bytes of locked-memory allowance. A separate
82 GiB anonymous mapping registered successfully in 2.92 seconds, with checks
at the beginning, middle and end. The service's actual registered payload was
85,784,503,040 bytes before padding. One 16,236,544-byte transfer took 294 µs at
the median, 296 µs with 23 synthetic readers. The tested single-thread staging
copy took 695 µs idle and 5,650 µs with those readers. The latter is a stress case.
See [transfer methodology](transfer.md). Registration success is specific to
the tested driver and process context.

The adaptive decoder retained an already uploaded payload when its decayed
score exceeded a same-layer inactive resident's by at least two. The four tasks
required 251.64 GiB of compressed decode uploads without retention and 130.72 GiB
with it. Promotions added 29.13 GiB of evictions and a separate device-local copy.
Even with zero re-encoding, swaps cost time, bandwidth, and space. The policy changes
physical location without changing the execution processor of an expert.

Reducing the admission threshold from 2 to 1.3 saved a further 11.49 GiB
of uploads across the four cases. Evictions grew from 29.13 to 43.24 GiB,
and throughput was 74.2 tokens/s. Keep 2 as the starting point. The seven
text responses still matched the fixed cold layout on all 807 positions.
On a separate programming case the earlier-promotion run read 1,017 tokens
in 4.84 seconds and generated 512 at 81.9 tokens/s. It then handled the
red image with no observed expert reads. Prompt content, order and length
are variables to test in any future tuning.

## Evidence

[Public measurements](../results/fast.json) contain aggregate latency, memory,
transfer, parity and sweep records. [report.py](report.py) derives them from
the private guest captures and rejects mismatched controls. The tested offline and CUDA sources are in `417585a`. The initial CPU
and integration paths were built with `b2e1584`, `cf7d431` and `f7ba28f`.
The reduced workspace and final dense unpack use the same storage layout.
The cold and swap implementations are in `6022334` and `ea12835`. The final
control also supports GPU-computed native weights stored in host memory.
See the [pinned guest source and test procedure](engine.md). The historical experiment used a source overlay.
No model weights, raw prompts, answers, routes or per-token probabilities are
stored in the public measurements.
