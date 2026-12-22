# Early generation on a single G4

21 December 2026 · [Start the API](../README.md#serve-on-a-g4) · [Loader](../loader/README.md#elastic-engram-cache) · [Previous release](dspark.md)

The 1221g image serves from a verified cache of frequent native Engram
rows while the original table fills on local SSD. The engine submits both
Engram layers for each DSpark window, including the anchor. It can rank
short sequences from up to 1,024 possible continuations. A guess can
warm the cache but has no say in the answer.

## Full download

On a continuous database implementation request, the first elastic
prototype **delivered 32.97 tokens/s** during the fill, up from 11.74.
Both runs include prefill, network waits and pauses, from the first
POST until the guest's flush marker. The chart plots complete 10-second
intervals. Each average includes its final partial interval too.

![Delivered tokens per second through the Engram fill](engram.svg)

| Same prompt, one fresh Spot guest per build | 1221a production | 1221e prototype |
|---|---:|---:|
| Guest model load | 18.52 s | 19.45 s |
| First position after POST | 5.45 s | 2.25 s |
| First 1,000 positions after POST | 116.11 s | 45.92 s |
| First 3,000 positions after POST | 154.55 s | 104.87 s |
| First 5,000 positions after POST | Past recording | 143.75 s |
| First minute, tokens/s | 4.97 | 24.32 |
| Last 30 seconds before handoff, tokens/s | 24.13 | 47.27 |
| Total delivered before handoff | 1,687 in 143.65 s | 4,643 in 140.81 s |
| Longest gap after first delivery | 885 ms | 470 ms |
| p95 gap between delivered positions | 414 ms | 116 ms |

These are two observations on different Iowa G4s. Provisioning varied.
From the successful VM request the old build reached its first position
at 62.21 s and the prototype at 89.80 s. VM creation alone took 18.20 s
and 50.56 s, respectively. Three earlier stockouts cost the prototype
another 127.10 s. The speed curve starts at the POST to isolate delivery.

The 1221e prototype used grouped DSpark windows, the elastic cache and
hedged reads. The **32.97** result predates the 1221g changes to prediction,
request budgets, early preload and prompt reservations. The captured
1221g production image passed its runtime hash check against the 1221g
development image. Its separate long-stream run was stopped before the
first request. The release-specific measurements below use the verified
development image. Use the [curve runner](../benchmark/curve.py) to
repeat the continuous measurement.

## Model startup and native replay

The release candidate ran on a fresh Iowa G4 with route tracing enabled.
The first arithmetic request had 16 uncached prompt tokens. VM creation
returned after 20.34 seconds. The API was ready 56.95 seconds after
submission and the first visible answer, **42**, arrived at 58.68 seconds.
Guest model load took 19.18 seconds. The loader observed at least
3.60 GiB of available host RAM and 1.26 GiB of free VRAM through the
resident run. It recorded zero OOM kills, no swap and no expert disk spill.

The same counting request that ran at 5.7 tokens/s on 1221a ran at
**37.9 tokens/s** on the candidate. Both accepted 28 of 30 drafts.
The four 192-token requests below followed immediately. They finished
about 50 seconds after the API opened. The runner repeated them after
the full Engram flush. The table uses engine decode time only. The
repeat had cached prompt prefixes. The speedup includes changes in
expert placement and drafting decisions as the session progressed.

| Tokens/s | During download | After handoff |
|---|---:|---:|
| Code | 27.2 | 134.6 |
| Prose | 12.0 | 78.5 |
| Reasoning | 17.3 | 99.3 |
| JSON | 33.7 | 141.4 |
| Pooled | 19.25 | 107.19 |

The controller repeated the entire sequence with native weights for
the observed routes. All 12 answers and finish reasons matched, including
the red square. All **1,576 returned positions** matched with their
top-five log probabilities. This checks the API's exposed precision on
these requests. It does not establish parity for every possible input.

## Memory pressure and long prompts

A separate test on a staged development guest used the release engine
with a simulated advancing SSD prefix and real generation-pinned reads
beyond it. The comparison used the same held-out
[workload](../../quant/fast/workload/README.md) with the full table local.
The first two public documents in the priority pack cover the shared
application instructions and manual, so this is a favorable case for
prompt reuse. A novel long document can still require many remote reads.

| Request | Input tokens | First text during fill | First text when local | Decode during fill |
|---|---:|---:|---:|---:|
| Chat 1 | 14,148 | 12.78 s | 7.46 s | 18.3 tokens/s |
| Chat 2 | 14,186 | 0.72 s | 0.47 s | 18.8 tokens/s |
| Chat 3 | 14,628 | 3.96 s | 1.43 s | 19.2 tokens/s |

All ten reply digests matched, including the tool calls and the return
after a conversation switch. Both paths missed the same fact in the
20,387-token resume question. That first resume took 45.61 seconds to
show text during the fill and 8.57 seconds locally. It remains a weak
case for the early reader.

Host loans of 2.16–2.31 GiB forced cache eviction before large allocations.
The loader released 361 slabs over the run, including refills. Minimum
sampled available memory was 3.10 GiB with no OOM kills. An earlier
trial reserved the same memory again while the loan was landing. It
took 58.73 seconds to show the first chat answer. Reserving once and
protecting the most useful slabs corrected that regression.

The frozen holdout used seed 564235372 and plan digest
`6527f453edbac27f4a8e3fe4cc581d4f4eb58919b05e7f0289fd3af164e24ea5`.
The controlled pressure tests started the cache after registration.
The release starts its 392 MiB priority prefix during the last expert transfers.

## Storage and request costs

At [regional Standard prices](storage.md),
29,746 planned GETs for the complete bulk load cost about **1.19¢**.
That includes 15,360 expert packets, 14,380 other ranges and six header
or metadata requests. The verified release also read a cache header,
16 index ranges and 145 slabs. It used 25,103 remote demand reads,
5,957 hedges and 10,000 predictions before handoff. Together those are
70,968 planned requests, about **2.84¢**. This excludes VM time, disks,
native replay, discounts and transport retries. The 4.25 GiB priority
archive adds about $0.085 per month at the Iowa Standard list rate.

Demand cost varies with prompt length and reuse. The pressure run used
265,689 remote demand reads. The prediction and hedge caps together
limit those two optional categories to **0.8¢ per start** at that rate.
The loader also caps slab refills. Cache failure leaves the original
read path available.

The prediction probe on seven public text prompts produced 1,024 possible
paths per five-position draft block. A trace replay with 146 hot slabs
estimated 2.58 million extra reads for all guesses. Only 0.4% of them
were later requested. With real reads and a fixed empty local prefix,
the uncapped pilot limited outstanding predictions to 128 and removed
14 of 274 batches of misses. Across the four longer requests it measured
34.14 tokens/s against 29.38 with grouped windows alone. It added about
25,000 net requests. Network timing can vary. The release limits total
speculation across requests as well as concurrency.

## Why the loader still writes the dense file

The routed expert payload streams directly to RAM and VRAM. The dense
file also supplies token embeddings and the vision projector. DSpark
reads its own section. The loader keeps writeback bounded so Linux can
reclaim clean file pages while CUDA registers the expert tiers.
Evicting 3.74 GiB of clean dense and DSpark pages on a loaded test
guest raised free RAM by 3.76 GiB and available RAM by just 11.7 MiB.
Arithmetic, count, slicing and vision still matched native results.
The cache budget uses available memory.

The [G4 SSD limit](https://docs.cloud.google.com/compute/docs/disks/local-ssd)
is 1,320 MiB/s across four devices. The two-part loader writes about
222 GB in total. At that rate the writes take 160.36 seconds. A full
development run finished in 160.50 seconds. Issuing Engram writes earlier
on the same stripe would compete with dense and drafter staging. The
priority cache uses the network and unpinned RAM independently.

## Can cold experts arrive later?

The release trace reached 370 of 4,320 initially cold paired experts
during the first arithmetic prefill. Nine were in layer zero. It needed
at least one such expert in every layer, including one ranked 384th in
its layer. Deferring the last four per layer would have caused ten
first-prompt misses starting in layer three. Each packet averages
15.58 MiB and must arrive before its layer can finish.

| Through request | Distinct initially cold experts used |
|---|---:|
| Arithmetic | 383 |
| Counting | 747 |
| Code | 1,383 |
| Prose | 1,773 |
| Reasoning | 2,141 |
| JSON | 2,433 |

The other 1,887 packets totaled 28.7 GiB. Which ones went unused was
known only afterward. These counts use original archive placement and
exclude the 344 extra GPU packets displaced into host RAM. An exact
lazy loader would need a demand path that can fetch any missing packet
and stall before use. The release keeps the existing expert readiness
gate.

## Release identity

* The 1221g production image was derived from its development image.
  The [expert index](../../quant/fast/wave3.md#archive) is unchanged.
* Engine and guest commit `6ec52d8`. Bundle SHA-256
  `7e7f875f5ebf7dc0b4182f14cfaf9f41102a40959275ee0b34552be17e625c44`.
  Basalt binary SHA-256
  `5c8a90100c207dbd5743d6edd01d8d425b622db419eba2ecba536091d9764a6e`.
* The [priority pack](../loader/elastic.py)
  contains rows ranked from 4,815,172 public tokens. Private traces
  and generated replies were excluded. The ranker checks the pinned
  tokenizer, source files and native mapping.
* Basalt 0.10.0, SM120 Release, RTX PRO 6000 Blackwell Server Edition,
  600 W, driver 580.196.07. The row archive, greedy sampling, eight-row
  verification window, DSpark, suffix lookup, FP8 KV, dynamic vision
  and 131,072-position limit match 1221a.
