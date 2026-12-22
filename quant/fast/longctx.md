# FMX1 foreground serving before the direct build

See [direct FMX1 measurements](phase2.md) for the same-chunk native
comparison, fused decode, larger prompts and current configuration.

The earlier build used kernel 3, 16 restored slots for DSpark and four
experts per prefill buffer. At 20K this recovered 500 MiB of free VRAM, matched all ten
replies and cut the six-row routine by 6.82 s. The faster schedule that
spent those bytes on larger chunks missed a fact. Keep 512 MiB of host
cache for switching among history, image and web turns.

On the four 192-token cases the GPU change alone took plain decode from
44.38 to 46.78 tok/s and mixed DSpark from 75.61 to 80.02 tok/s. Prefill dominates the interactive
routine. [Reproduction and profiler method](engine.md#streaming-on-2016d).

## Serving gate

I booted **dev** from the [matched 2016d pair](../../startup/results/fmx1.md#parallel-launcher).
Stock no-draft load took 17.96 s from `fmx_start`. Engram switched to
direct reads at +159.93 s. The launcher skips DSpark and the stock
binary rejected drafting even after staging it. A guest rebuild at `79e8ca4`
gated drafting on the [runner's](longctx.py) SHA-256 check of the
7,959,266,880-byte drafter. Neither image was republished.

The control (`ef66d3e`) streamed 257,274,332,416 expert bytes from
the [uniform archive](../../startup/results/fmx1.md#certified-iowa-archive). The native expert extent stayed sparse. We used
131 GPU / 121 compact / 132 pinned cold per layer, threshold 2, FP8 KV,
dynamic vision, one slot, DSpark 6, 32 draft experts per stage,
`--reproducible`, greedy decoding and thinking off. Guest loopback timing
starts after direct handoff and warm-up on a 600 W RTX PRO 6000 with
driver 580.196.07, CUDA 13.0 and 23 CPU workers.

| Six-row trial | Free VRAM min, MiB | Engine HWM, GiB | MemAvailable min, GiB | Return cache, tokens | First text on return, ms | Return gap p95, ms |
|---|---:|---:|---:|---:|---:|---:|
| 20K together | 1,126 | 164.34 | 8.71 | 20,416 | 685 | 54.0 |
| 20K switched | 1,126 | 164.34 | 8.75 | 20,416 | 650 | 47.5 |
| 128K + image + web | 1,034 | 164.35 | 7.87 | 0 | 298,177 | 46.0 |
| 128K + image + web, RAM cache | 1,034 | 163.96 | 7.85 | 128,927 | 759 | 46.4 |
| 260K + image + web, RAM cache | 912 | 163.93 | 7.49 | 260,059 | 828 | 50.2 |
| Updated GPU, 20K switched | 1,626 | 163.85 | 8.37 | 20,416 | 637 | 44.3 |

Seed 3370006571 took 187.31 s together and 187.70 s switched at 20K.
All replies matched. With an intervening image and web exchange,
[single-slot parking](../../basalt/src/program/serve/session_write.cpp)
replaced 122 MiB of long history with the image prefix. The return
reread 128,960 tokens. With `--conversation-cache-mib 512 --conversation-cache-slots 4`
the control restored the prefix in 9.3 ms and read 33 new tokens.
All ten replies matched across the cache settings.

At the 262,144 ceiling the control read 260,057 tokens in 597.07 s and
restored the prefix in 17.4 ms. All long runs answered `Red` and recovered
the first-page fact. The first 260K lookup gave one valid alias. The
literal check required both joined by “or” and remains flagged.

**Historical holdout.** Seed 430 matched the [original plan digest](../results/workload.json).
Plain and six-row both called search on an unforced astronomy question,
gave a language in place of a region and recovered the first-page law
on return. DSpark introduced no additional retrieval failure in this pair.

## Critical path

The [per-layer measurements](longctx_layers.csv) use the identical
14,211-token edit input. Times below are mean milliseconds per pass,
weighted by actual layer visits. Passes include the plain prediction
steps at request boundaries. The verification row includes only full
six-row windows. Raw DMA and host times overlap execution.

| Phase | Passes | Layer total | Dense / attention / shared | Head | Restore + patch exposed | Cold wait exposed | Routed products | CPU tail | Engram wait |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain token | 134 | 25.30 | 9.16 | 0.88 | 7.78 | 3.49 | 2.02 | 1.92 | <0.01 |
| Six verified rows | 19 | 70.80 | 8.83 | 0.88 | 22.54 | 21.45 | 10.67 | 3.79 | 0.01 |
| Plain prefill, first 8,192 rows | 1 | 2,495.22 | 417.66 | — | 27.11 | 15.63 | 728.25 | — | 128.27 |
| DSpark prefill, 1,024 rows | 13 | 1,592.54 | 59.39 | — | 76.90 | 82.65 | 311.48 | — | 0.13 |

The head is outside the 40 layers. Residual time includes routing, joins,
mixes and submission gaps. Cold uploads took 6.96 and 36.51 ms per
decode pass, evictions 1.47 and 8.28 ms. GPU waits for the CPU join
word were much shorter than the host's 5.57 and 29.27 ms joins.
The first plain chunk spent 128.27 ms waiting for Engram. Its second
chunk spent under 0.01 ms. During six-row prefill **918.92 ms** of
compute-stream waiting per 1,024 rows overlapped host-to-device copies
of expanded compact weights. The 20K routine spent 176.03 of
187.70 s in prompt processing, transferring 3.01 TB of paired cold
weights alone. Freeing decode scratch makes larger chunks possible and
reduces repeated passes over both host tiers.

**Suffix lookup.** On the same SWE-bench edit slice, the policy chose
suffixes in 0/6 read and 0/21 write windows. Suffix acceptance has no
denominator. All-draft acceptance was 22/24 and 89/90 with lookup,
22/24 and 88/88 without. Both actions matched exactly. No suffix tuning.
The diagnostic build flushes the slot writer because cancelled tools
can otherwise leave its window lines buffered past the next request.

## Paired rANS and scratch reuse

I chose the GPU path. Restore and cold waits together cost 11.27 ms
per plain pass and 43.99 ms per full verification. CPU wait was much
smaller. [Kernel 3](../../basalt/src/fmx/device.cu) specializes the published paired
`2-1024-10` layout. It keeps the context flags in registers and replaces
one of two shared-memory pages while prefetching another. Small batches
read candidate words before the ballot and select by warp shuffle.
The separate scale patch and native expert products remain in place.

On [four alternating hot and four cold experts](longctx_restore.csv)
the mean of two CUDA-event medians fell from 94.27 to 48.78 µs for one
expert and 251.39 to 163.23 µs for six, including patches. Each pass
used 16 warmups and 96 timings, in kernel order 2, 3, 3, 2.
Compute Sanitizer memcheck and synccheck reported zero errors.
The probe checked exact native bytes after the archive's signed-zero
normalization and the untouched tail for 1, 6 and 8 experts. These
sanitizer runs covered the CUDA reconstruction probe only.

[Tiled verification](../../basalt/src/fmx/engine.cpp) submits the existing grouped products
on the restore stream. The original row indices and processor assignments
stay fixed. Hot products overlap cold DMA. For three or more cold uploads
the first group can run during the last copy. At 16 slots, restored
scratch falls from 676,823,040 to 300,810,240 bytes. Both four-expert
prefill buffers can borrow it, saving another 150,405,120 bytes in
prefill. One foreground request and disabled read-ahead allow this reuse.

**Why keep the original prompt schedule?** Spending the recovered memory
on 2,048-token chunks (`tile20`) cut the routine from 187.70 to 94.89 s and paired
cold prefill traffic from 3.01 to 1.46 TB. It also lost the first
retrieval. The answer described a school type without naming it. The
same run with the old decoder (`tileonly`) produced the same ten replies,
including the miss. The new decoder alone (`decodeonly`) kept all control
replies. The larger chunks passed a fresh holdout (`fresh-b`) but changed
three replies. A 1,024-token schedule on later prompts (`six20` and
`stable20`) missed the same fact. A 16-expert prefill batch (`same20`)
also changed the first fixture's probabilities relative to
the four-expert reference. I rejected both changes. The planner reserves
the savings both when estimating space and when checking actual free VRAM
after allocation. It can release the reserve at the smallest chunk.

## What changed for a user

The controlled six-row comparison used `base02` → `fixed20` with
the original CPU header. The GPU build is `5050399`, kernel 3, 16 slots.
First means the first visible text or a complete tool call. All values
below are milliseconds. Chat 1 requested an optional web search instead
of text on both builds, so the structural check flagged it both times.
Chat 2 addressed the skiing follow-up. Chat 3 addressed the two-day
limit but repeated a location. The replay does not validate travel advice.

| Call | First or tool ready | Completion | p95 token gap |
|---|---:|---:|---:|
| Chat 1 (tool) | 24,865 → 23,916 | 24,865 → 23,916 | 63.1 → 56.9 |
| Chat 2 | 2,085 → 2,021 | 5,464 → 5,151 | 36.3 → 34.0 |
| Chat 3 | 2,699 → 2,672 | 6,650 → 6,331 | 37.0 → 34.2 |
| History lookup | 57,675 → 55,082 | 57,749 → 55,152 | 43.2 → 40.3 |
| Web search (tool) | 38,549 → 36,929 | 38,549 → 36,929 | 48.1 → 45.4 |
| Web open (tool) | 3,628 → 3,467 | 3,628 → 3,467 | 64.3 → 60.1 |
| Cited answer | 7,535 → 7,340 | 7,917 → 7,695 | 47.6 → 43.7 |
| Return | 650 → 637 | 791 → 769 | 47.5 → 44.3 |
| Edit read (tool) | 39,391 → 38,881 | 39,391 → 38,881 | 74.0 → 66.0 |
| Edit write (tool) | 2,685 → 2,580 | 2,685 → 2,580 | 82.1 → 72.1 |

All ten replies matched, including tool arguments, the retrieved school
type and the return after three web turns. Pooled decode rose **60.39 →
65.47 tok/s** for 680 generated tokens. Elapsed time fell 187.70 →
180.89 s (3.6%). The gain remained 3.3–4.3% when omitting any one
conversation. The 2,096 promotions, 34,053,054,640 eviction bytes
and 34,047,554,480 device-copy bytes matched. The low point for free
VRAM rose by 500 MiB. The response time still mostly comes from prefill.

For a cold history, **plain mode finished the routine sooner**. Its
20,413-token lookup fit 8,192-token chunks and ran at 2,018 tok/s.
The drafter's memory footprint left room for 512-token chunks on that
call (371 tok/s). Plain mode (`plain20` → `old0a`) kept all ten of its
own replies. Elapsed time fell 66.80 → 64.03 s and decode rose 43.36 →
45.92 tok/s. Plain and six-row runs generated different text (722 vs
680 tokens). Use the within-mode pairs to attribute gains.

The [runs](longctx_runs.csv) and [calls](longctx_calls.csv) include
the frozen plan and executable digests, raw byte counts and per-request
timings. Free VRAM, host MemAvailable and engine RSS are sampled every
10 ms from warm-up completion through the last response. HWM is the
engine process high-water mark, including load. Shorter dips can escape
sampling. Pooled decode divides total generated tokens by total engine
decode seconds. Delivery p95 uses the nearest rank among adjacent
positions in the logprob stream, including tool arguments. Tokens in one
event arrive together. A stop token can count toward usage without delivery.

## Zen 5 on the same GPU build

Only the guest copy of `host_dot.hpp` varied between `5ab653b` and
`2d88522` (merged in `c29ab89`). Each rebuilt the engine object and
relinked the server. The original rebuilt executable compared byte for
byte equal to the candidate. The CUDA object retained SHA-256
`b8b9a3d378f2e7d047f46dc8623067f244d74b4f7cd43dfc6b1bcbe6c60a87cf`.

The untraced four-case checks (`timedbase*`, `finalparold*`,
`finalparzen*`) used 192 generated tokens per case. Plain decode with
the new GPU measured 46.78 → 46.70 tok/s and mixed DSpark 80.02 → 80.40
when adding the tuned CPU header. All eight fixtures, including vision,
matched the corresponding native oracle for each build and mode. This
covers answer, finish and all five alternatives at each of 808 returned
positions. The oracle replayed the control's routes with native weights.
Long history used retrieval and reply comparisons on the control.

The short checks ran original first for plain and tuned first for DSpark.
The completed 20K pairs below ran original → tuned on the frozen plan.
All ten replies, cache hits, draft counts and transfer counters matched
within each mode. The opening tool flag persisted.

| 20K pair | Decode tok/s | Decode seconds | Whole routine, s | Return first text, ms | Return gap p95, ms |
|---|---:|---:|---:|---:|---:|
| Plain (`old0a` → `zen0a`) | 45.921 → 45.967 | 15.7227 → 15.7068 | 64.031 → 63.580 | 651 → 639 | 26.75 → 26.63 |
| DSpark (`old6a` → `zen6a`) | 65.508 → 65.513 | 10.3804 → 10.3796 | 180.161 → 179.951 | 639 → 639 | 44.26 → 44.22 |

No material CPU regression was visible. The differences are too small
to claim a serving speedup from one pair. Most CPU work was already
hidden behind GPU work in the diagnostic trace.

**Validation limits.** The reverse-order series was stopped on request
to release the G4. The plain reverse pair printed 63.973 s tuned and
64.078 s original before shutdown. Its full logs were not collected, so
the table uses only fully verified pairs. The 128K and 260K
results are for the control. The final GPU build passed the frozen 20K
retrieval and return. Its extra 128K confirmation and repeat of the
holdout were canceled. The fresh pair (`fresh-a` → `fresh-b`, 131.44 →
87.19 s) tested the rejected large-chunk schedule. Both passed all ten
checks. That timing does not measure the retained build.

The G4 and its auto-delete boot disk were absent from both project
listings after deletion. Its four local SSDs were attached as auto-delete
scratch. The published archive, images and unrelated resources were unchanged.
