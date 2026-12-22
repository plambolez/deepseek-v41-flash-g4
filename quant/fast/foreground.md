# Foreground decode on one G4

21 December 2026 · [Run data](foreground_runs.csv) · [Request data](foreground_calls.csv) · [Reproduction](engine.md#streaming-on-2016d) · [Hardware](../../G4.md)

On one Iowa `g4-standard-48`, the same row archive went from **51.3 to
57.7 tokens/s plain** and **85.3 to 97.8 tokens/s mixed**. That removes
2.16 and 1.49 ms respectively per generated token. The hardware has
headroom in some stages even when others approach their bandwidth limits.

## Matched decode

The control was `88e8716`. The final engine was `2e0cdcb`. Both ran
the unmodified 1214 model on the same Spot guest, CUDA 13.0, SM120, 23
CPU workers, FP8 KV, one 131,072-token slot, dynamic vision, greedy,
thinking off, reproducible, kernel 3, four experts per prompt stage and
1,024 short prompt rows. The [archive and profile](wave3.md#archive)
were unchanged. Mixed runs used DSpark 8 with 32 experts per stage,
suffix 3 and tile 16. Plain runs disabled drafting and omitted the tile.

Each figure comes from one warm run of four 192-token fixtures after
direct Engram handoff. Pool generated tokens over total decode time.
The timed builds had no route or layer tracing. The mixed rate depends
strongly on how predictable the text is.

| Fixture | Plain tokens/s | Mixed tokens/s | Mixed p95 delivery gap, ms |
|---|---:|---:|---:|
| Code | 54.6 → 57.7 | 109.5 → 125.0 | 43.9 → 43.4 |
| Prose | 53.6 → 58.6 | 66.6 → 70.8 | 31.2 → 31.4 |
| Reasoning | 50.5 → 57.4 | 75.9 → 89.5 | 39.7 → 36.3 |
| JSON | 47.2 → 57.1 | 104.7 → 131.5 | 56.9 → 48.0 |
| **Pooled** | **51.336 → 57.732** | **85.329 → 97.776** | |

The traced integration build (`x7full`) supplied the routes for native
MXFP4 replay (`x7oracle`). Both final modes matched the native replay on
all **808 returned positions**, including full replies, finish reasons,
the top five probability records and the vision answer `Red`. Full
vocabulary logits are unavailable through the API. Packed runs kept
the native expert extent empty. The widened product probe matched
CPU1 at widths 1–8 and native paired products through 16 rows. Compute
Sanitizer memcheck with full leak checking and synccheck found no errors.
The core cache, speculative policy, prefill planner, ops, MQA, index and
attention output tests passed, as did `quant/check` and `startup/check`.

## Switched conversations

The [routine draw](workload/README.md) used development seed
`4060856000`, four conversation slots and a 512 MiB cache. Both runs
used plan SHA-256 `99b30d0cadd5498f8e6bd46a5156ee5c415f5b7f499ef52d66b5f9b70efcc616`.
The integrated candidate (`x8draw`) preceded final input checks in
the compact kernel launcher. The CSVs identify each binary by SHA-256.

| Call | First text or complete tool, ms | Result |
|---|---:|---|
| First chat message | 7,281 → 7,332 | Same reply |
| Second | 484 → 413 | Same reply |
| Third | 392 → 316 | Same reply |
| Long lookup | 10,914 → 8,574 | Correct |
| Web search | 7,691 → 5,348 | Same tool call |
| Return after switching | 579 → 524 | Correct |
| Edit write | 2,386 → 2,209 | Same 142-token tool call |

All ten replies matched. Total elapsed time fell **46.710 → 38.873 s**
(16.8%). Three new conversations reused 8,192 system tokens apiece.
Omitting any one conversation still saved 14.8–21.0%. The first chat
started 51 ms later and web search p95 delivery rose 35.7 → 56.7 ms.
Both runs failed the same web answer check by calling a tool again.

An isolated 20,284-token lookup read **1,783 tokens/s** on the candidate
and 1,802 on the control. After the same one-token chat, the candidate
recomputed all rows in 10.97 s with reuse off and read 12,092 fresh rows
in 8.60 s with reuse on. Report cached rows separately. Counting the whole
prompt in the latter throughput would overstate ingestion speed.

The isolated and switched lookup returned the same answer and token
ranking but different probabilities. Both the original and new engines
exhibited this. With matching history the top five records matched
exactly, including between reuse off and on. The
[`--prime-root` check](engine.md#streaming-on-2016d) records the
preceding request to guard against mixing these comparisons.

## Long history and RAM

The final binary ran the 262,144-token ceiling with the historical
260K plan (seed `3370006571`). The 260,057-token lookup reused 8,192
tokens and ingested the remaining 251,865 at **2,958 tokens/s**.
After vision and a conversation switch, it restored 260,059 tokens and
returned correct text in **615 ms**. The image answer was correct.
The [two prior content flags](wave3.md#context-and-memory) recurred.
The opening chat issued a tool call and the lookup returned only
`COMPASS` where the literal check expects `COMPASS or BeiDou-2`.

The minimum available RAM was **3.14 GiB**, just above the 3 GiB goal,
with **684 MiB** minimum free VRAM and no guest swap. This validates
serving at long context. Fresh boot has different memory pressure from
concurrent downloads and dirty pages.

## What changed and where to look next

* **GPU products.** Sixteen warps share the decoding table. Unrolling
  the row and bounding registers reduced an eight-expert, three-row
  sample from about 200 to 157 µs with identical floats. Interleaving
  two independent streams per warp was slower. A short CUDA trace put
  the 1.324 GB BF16 output projection at 0.863 ms, about 1.53 TB/s
  against [1.60 TB/s nominal](../../G4.md). Focus kernel work on
  expert products and short transfers before the output projection.
* **Expert placement.** Eight GPU slots per layer hold frequently used
  CPU1 packets. The existing arithmetic follows each packet. Warming
  predicted rows on the three CPU cache groups brought reported CPU
  batch throughput to 166.6 GB/s plain and 154.0 GB/s mixed. These are
  effective rates including cache hits. The router overlaps a 7 MiB
  transfer with attention and verifies the pointer before reuse. Across
  the full process it used 4,211/9,725 predictions plain and 3,796/6,587
  mixed. The misses cost 40.5 and 20.5 GB. The next experiment should
  use confidence and elapsed attention time to shorten or skip low-value
  transfers, measuring p95 delivery as well as mean decode.
* **Drafting.** DSpark offers its whole five-token block. The policy
  prices an additional verification row at a quarter of a one-row
  round. The final mixed run used 252 draft blocks instead of 272.
  Improving acceptance on prose and reasoning has the most leverage.
  Doubling draft experts to 64 left only 989 MiB free before prefill
  and failed the first probability check. Keep 32 for this layout.
* **Cold start.** This session reused a development guest. The
  [previous fresh row boot](wave3.md#cold-start) ran out of RAM.
  The [subsequent cold checks](../../startup/results/row.md) cover
  writeback, expert registration, automatic zone fallback and direct
  Engram handoff with the one-row placement.
