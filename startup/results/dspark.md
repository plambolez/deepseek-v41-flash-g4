# Production DSpark on one G4

21 December 2026 · [Start the API](../README.md#serve-on-a-g4) · [Decode measurements](dspark-decode.csv) · [Earlier row trials](row.md)

The 1221a launch used the [1214 row index](../../quant/fast/wave3.md#archive)
and an eight-row verification window with DSpark and suffix drafting.
The first production boot averaged **99.98 tokens/s** across code, prose,
reasoning and JSON after Engram became local. With tracing off the same
binary on the same VM averaged **100.10 tokens/s** with drafting and
**58.86 tokens/s** without it.

## What the first user sees

Two fresh `g4-standard-48` Spot VMs in us-central1-b used the same
production image ID and pinned archive. Both answered `42` to
`Reply with only the result of 17 + 25.` with 16 uncached prompt tokens,
greedy sampling and thinking off. The first launch enabled route tracing
and top-five probabilities for native verification. The second used
`startup/serve` from local main with only a private output directory
specified. A loopback client posted the prompt as soon as the API was ready.

| Seconds | First boot, verification | Ordinary serving |
|---|---:|---:|
| VM creation returned, from submission | 74.72 | 19.40 |
| Guest model load, duration | 19.29 | 19.87 |
| API ready, from submission | 112.52 | 57.84 |
| First visible text, from POST | 2.54 | 2.59 |
| **First visible text, from submission** | **115.06** | **60.43** |

Submission starts after the controller checks for an active G4, before
requesting a VM. The ordinary launch took **61.63 s from command invocation**
including that check. The guest duration overlaps the controller clock.
GCE recorded 72.10 s and 16.39 s for the two insert operations. The
first boot disk was still restoring about 40 s after submission. The
two observations cannot establish a typical provisioning time or
attribute the difference to one cause.

The API starts accepting prompts before the 202,758,032,400-byte Engram
table is local. On the verification boot, the engine was ready 19.29 s
after guest loading began. Direct local reads started at 162.68 s on
that clock, about **143 seconds after readiness**. The first two prompts
used 3,414 remote and 171 local page reads. The count from 1 to 12 ran
at **5.7 tokens/s** while the table filled. The same count reached **96.5
tokens/s** in the later mixed run. Both accepted 28 of 30 drafts.

The early count completed in 8.97 s with a 1.14 s longest visible pause.
The [earlier 60.87 s launch](row.md) took 11.58 s for the same count
with a 0.54 s longest pause. Those were different VMs and the earlier
one ran without drafting. A faster total can still feel uneven.

## Model loading and memory

On the verification boot the two planning blocks passed their checks
0.51 s into guest loading. The full 7,959,266,880-byte drafter passed
SHA-256 and the dense flush at 14.86 s. The last required expert transfer
finished at 19.19 s. The engine used 176 host workers and 88 GPU receive
slots with four expert retries. The [bounded writes](../loader/README.md#stream-into-basalt)
kept peak sampled dirty pages to 163 MiB.

The engine registered 76,540,491,264 bytes of paired experts and
78,078,328,832 bytes of compact experts. The native expert extent stayed
sparse with zero payload bytes. Minimum sampled available host memory
was **4.41 GiB**, minimum free VRAM was **1.27 GiB** and the engine's
RSS high-water mark was 165.83 GiB. Sampling ran every 100 ms through
the end of the resident run. Linux reported zero OOM kills after native
replay and again after both warm checks.

On the ordinary boot the full drafter passed at 16.02 s of guest loading.
Through the first answer and API checks, minimum available host memory
was 4.31 GiB and minimum free VRAM was 1.44 GiB. It recorded zero OOM
kills and zero expert spill. The client verified `/health`, discovery of
`ds41` through `/v1/models` and the streamed answer on port 8080, then
stopped the server before the background download completed. These
checks cover one active request and short prompts. The configured
131,072 positions were not exercised in full.

## Decode and native comparison

The [production check](../README.md#stream-the-certified-fmx1-archive)
ran the arithmetic and counting requests during staging, then slicing,
four 192-token requests and vision. It replayed the same prompts with
the original native weights for the observed routes. All answers, finish
reasons and top-five log probabilities matched at **808 returned positions**,
including the red square. This compares what the API exposes.

| Tokens/s after direct handoff | Boot with tracing | Plain | DSpark |
|---|---:|---:|---:|
| Code | 127.4 | 58.9 | 126.8 |
| Prose | 72.9 | 59.9 | 73.1 |
| Reasoning | 91.5 | 58.6 | 91.5 |
| JSON | 133.0 | 58.1 | 133.9 |
| **Pooled** | **99.983** | **58.860** | **100.096** |

The two [warm trials](../../quant/fast/engine.md#warm-trials-on-a-row-guest)
reused the same verified native pair, drafter and local Engram. Each
restarted the installed engine, streamed the experts again and checked
all 808 positions against that boot's native responses. Both DSpark
runs accepted 522 of 642 drafts across the four longer prompts. The
pooled rate divides 768 generated tokens by total engine decode time.
It excludes prefill and startup. Delivery gaps in the CSV come from the
controller for the traced run and guest loopback for the warm runs.

## Release identity

* The 1221a production image was derived from its development image.
  Runtime file hashes matched after removing the compiler and source.
* Guest and engine commit `dd1f043`, controller `839a0ee`, serving messages
  `1fa38c4`. Source bundle SHA-256
  `91a7dee602d21d83716f9e02c887f9fb76833ebfe865782da6f776df328de707`.
  Basalt binary SHA-256
  `498b08cbf04cf7612ab9c74966ae5f9adac75971c164e3b72d66c6e63230b381`.
* Basalt 0.10.0, SM120 Release, CUDA 13.0, RTX PRO 6000 Blackwell Server
  Edition at 600 W, driver 580.196.07. FP8 KV, dynamic vision, reproducible
  drafting, 32 draft experts per stage, suffix 3, tile 16, four conversation
  slots sharing 512 MiB. The plain run disabled drafting and omitted the tile.
* [Rollback](../README.md#serve-on-a-g4) needs a compatible image in your project.
  The [2016d build](fmx1.md#certified-iowa-archive) used a different, uniform archive.
