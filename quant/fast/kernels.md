# Mixed-width expert products on one G4

21 December 2026 · [Runs](kernels_runs.csv) · [Requests](kernels_calls.csv) · [Reproduction](engine.md#streaming-on-2016d) · [Earlier foreground tests](foreground.md)

The [paired decoder](../../basalt/src/fmx/row_decode.cuh) loads four
table entries at a time and refills its compressed stream on demand in
the 16-warp product kernel. The [compact GPU kernel](../../basalt/src/fmx/fused.cu)
expands eight flags per byte and chooses a fixed width per expert block.
An expert with one input can run alongside wider experts without testing
for unused inputs in every dot product. Placement, dispatch, drafting
and prompt policy stayed fixed.

## Decode

One Iowa G4 Spot guest, RTX PRO 6000 Blackwell Server Edition at 600 W,
driver 580.196.07, CUDA 13.0, SM120, Release, 23 CPU workers. Both builds
used the [row archive](wave3.md#archive) and [same settings](foreground.md#matched-decode)
with one 131,072-token slot, dynamic vision and FP8 KV. Each warm run
pooled four 192-token fixtures over engine decode time after direct Engram
handoff. Mixed runs used reproducible DSpark 8 with suffix 3 and tile 16.
Plain runs disabled drafting. Timed runs omitted route and layer tracing.

| Fixture | Plain tokens/s | Mixed tokens/s | Mixed p95 delivery gap, ms |
|---|---:|---:|---:|
| Code | 58.2 → 58.9 | 126.2 → 127.4 | 43.27 → 42.41 |
| Prose | 59.1 → 60.3 | 71.5 → 72.9 | 30.72 → 30.43 |
| Reasoning | 58.2 → 58.5 | 90.3 → 91.4 | 35.71 → 35.34 |
| JSON | 57.5 → 58.1 | 133.0 → 134.1 | 47.61 → 46.52 |
| **Pooled** | **58.239 → 58.940** | **98.773 → 100.073** | |

The table compares the last control runs (`aplain`, `a2` at `618a55c`)
with `rplain` and `rmix` at `08c09e3`. The first mixed control (`a1`)
measured 98.561. A paired-only prototype measured 98.888 and 99.175
in opposite orders against those controls, and 58.791 plain. The
[run data](kernels_runs.csv) give execution order and binary SHA-256.
The final pair ran once. Plain reasoning p95 rose 21.71 → 22.22 ms.

Both mixed builds accepted 522 of 642 drafts over the same 249 rounds.
Total decode fell 7,775 → 7,674 ms. The 68 two-row and 61 three-row
passes accounted for 60.5 ms of that saving in the verification log,
excluding the initial single-row anchors.

The trace from `routes` supplied the expert union for native MXFP4
replay (`oracle`). Plain and mixed matched all 808 returned positions,
including the top five alternatives, replies, finish reasons and the
vision answer. The API does not expose full vocabulary logits.
The [product test](../../basalt/tests/kernels/fmx1_parity.cpp) matched CPU1
at widths 1–8 and native paired products at 1–16 bit for bit, including
uneven groups. Ops parity passed. Compute Sanitizer memcheck with full
leak checking and synccheck reported zero errors and no leaked bytes.

## Interactive replay

The [frozen draw](workload/README.md) used development seed `3165088612`,
four conversation slots and a 512 MiB cache. Both builds used plan
SHA-256 `54c3b48b9e230b54cbeef9f84cc0647644474b34e5aaccca8ec85e2d4f88f4ad`.
All ten replies and tool calls matched and passed the content checks.

| Call | First text or complete tool, ms |
|---|---:|
| Chat 1 | 7,528 → 7,441 |
| Chat 2 | 1,010 → 1,009 |
| Chat 3 | 868 → 870 |
| Web search | 5,562 → 5,560 |
| Web open | 2,250 → 2,245 |
| Web answer | 3,193 → 3,193 |
| Return after switching | 505 → 502 |
| Edit write | 1,858 → 1,854 |

Elapsed time fell from 42.006 to 41.755 s. Prompt processing accounted
for 224 ms of the 251 ms difference. Generation of the same 597 tokens
saved just 19 ms. The small change on this draw gives little evidence
for a perceptible improvement across conversations.

## Integrated loader check

On a second Iowa G4 the [new loader](../../startup/loader/README.md#stream-into-basalt)
at `8b511f0` used the same pinning limit, archive and 88 GPU receive
slots. Expert loading on that guest took **21.15 → 14.33 s** for the
short no-draft check. This interval runs from FMX1 planning through
the last required expert transfer. The host can download one batch
while CUDA registers later batches.

The full checks on this guest matched the same native replay in both
modes. Mixed measured 100.982 tokens/s (`fmix`). Plain measured 58.450
(`fplain`), including a 317 ms gap in JSON during a boot disk attachment.
The isolated check (`fquiet`) measured 59.749 with a 24 ms maximum JSON
gap. Both plain results are retained. The same interactive draw (`fdraw`)
matched every reply and tool call in 42.562 s. This second machine
checks integration. Use the first machine for the matched kernel comparison.
