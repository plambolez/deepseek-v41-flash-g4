# DeepSeek V4.1 Flash 1214 on the single G4

Checked 2026-12-20 against the [official release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
and [configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json).
Pin 1214 for comparisons. Earlier Flash and 1017 results need their own labels.
The [DeepSeek catalog](https://huggingface.co/deepseek-ai) lists this multimodal model at 763B parameters. Start with text to isolate the serving path.

## Artifact identity

Use the [native Basalt pack](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt)
as a reproducible reference. The same repository offers a much smaller IQ1
pack. The native pair totals about 511 decimal GB (476 GiB). The publisher
reports MXFP4 routed weights, MXFP8 projections and BF16 input and output
matrices. See the [section map](basalt/docs/model-file/deepseek.md#deepseek-native-pack).
Routed experts use layout v5, type 39. Projection scales from 32 × 32
blocks repeat on each of 32 rows in type 46. Engram uses type 43.
DSpark resides in its own section with three prediction layers and a
five-token draft block. Its target features come from layers 37–39.
Check the [first](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt/blob/main/DeepSeek-V4.1-Flash-1214-01.basalt)
and [second](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt/blob/main/DeepSeek-V4.1-Flash-1214-02.basalt)
file metadata. These are published SHA-256 values, not hashes measured locally.
From the directory containing both files on Linux run

```bash
sha256sum --check <<'HASHES'
8e4eff92411240ae426dbc2a4712b610317f6a013017bd6c6290af20fef9ad5c  DeepSeek-V4.1-Flash-1214-01.basalt
4ec246e59ccaec4e13e7825b71a477fcd34aeac5be2af86850e11d5b912b82e9  DeepSeek-V4.1-Flash-1214-02.basalt
HASHES
```

Hashing scans the full files. Exclude it from load timing and record cache
state. Log repository revision, both hashes, tokenizer, chat template,
thinking mode and generation options. Keep the upstream checkpoint separate
from the engine-specific pack. A source checkpoint, reference pack and
second full pack would consume roughly 1,428 GiB before scratch and caches.

## What a token uses

* The text stack has 40 main layers, width 5,120, four hyper-connection
  streams and 129,280 vocabulary entries. The untied BF16 embedding and head
  each contain 1,323,827,200 bytes. A token needs one input row. Computing
  full logits touches the wide output matrix. Look at head time separately
  when expert stalls fall.
* Each layer has a shared expert and six selected from 384 routed SwiGLU
  experts, intermediate width 2,304. The config specifies sqrtsoftplus,
  normalized top-k and routing scale 1.5. The 15,360 routed experts alone
  have 543.58 billion scalar weights. A plain token selects 240 blobs,
  4.20 GiB of packed weights if each is read once. This is logical work
  across all tiers. See [the miss budget](BASALT.md#start-with-the-price-of-a-miss).
* [Native blocks](basalt/include/basalt/ggml/ggml_common.h) have 16 bytes
  of paired 4-bit values and a shared exponent byte for each 32 weights.
  That is 4.25 bits per weight. The gate and up matrices each have 2,304
  rows of 2,720 bytes. Down has 5,120 rows of 1,224 bytes. Each is
  6,266,880 bytes before padding. Inspect actual strides and offsets in
  the pack before specializing loads. FP4 storage alone says nothing
  about Tensor Core use by the one-row decode kernel.
* Engram at zero-based layers 1 and 14 adds token-history lookups. The
  [native converter test](basalt/tools/convert/test_checkpoint_deepseek41.py)
  and [row decoder](basalt/src/models/deepseek41/engram_rows.hpp) show 256
  FP8 values plus eight scale bytes per row. The two tables total
  (384,006,168 + 384,016,682) × 264 B = 188.83 GiB. Keep direct reads
  for the baseline. The entire table alone exceeds nominal host memory.
* [Hash geometry](basalt/include/basalt/models/deepseek41/kernels.hpp)
  gives three n-gram lengths (2, 3, 4) × eight heads × two layers, or
  48 logical rows and 12,672 useful bytes per token. The generic reader's
  introductory 16-row example describes different geometry. Its [implementation](basalt/src/ngram/ple_reader.cpp)
  deduplicates pages, handles split rows and supports caching. At one
  4 KiB page per row that would be 192 KiB per token, 24 GiB over 128K.
  Cross-page rows increase this and reuse reduces it. At 10 plain tok/s
  that's only 480 page requests/s, yet the last completion before layer 1
  can still stall generation. Record reader requests, hits, deduplication,
  bytes, submit and collect wait separately from expert refills.
* Subtracting routed experts and Engram from rounded pack size leaves
  roughly 18 GiB for **everything else in the files**. This includes
  optional components, metadata and the drafter. Use the planner for
  actual residency. Never charge the whole remainder as permanent VRAM.

## Why context capacity and prompt latency differ

There are 64 query heads, one 512-wide KV latent, 64 rotary dimensions,
query rank 1,280 and eight output groups with rank 1,024. The local window
is 128 positions. The sparse path uses 32 index heads of width 128, up to
2,048 candidate blocks of eight and top 512 compressed rows. The model
specifies index sources 2, 8, 14, 20, 24, 28, 32, 36 and candidate source
20. Only four layers own growing compressed KV stores. YaRN extends the
configured 65,536 origin by 16 to 1,048,576 positions. Capacity alone
does not establish useful retrieval at any length.

Basalt's [cache layout](basalt/include/basalt/models/deepseek41/attn_index.hpp)
makes the name `--kv fp8` easy to misread. The 136-slot local rings use
528-byte FP8 rows. Compressed latents use packed FP4 with scales (288 B),
and index keys use 80 B including padding. For even position count P,
[context_policy.hpp](basalt/src/models/deepseek41/context_policy.hpp) counts

    layers 2, 8, 14 at ratio 2 and layer 20 at ratio 1
    rows = 3 × (P/2 + 1) + (P + 1)
    packed bytes = 368 × rows + 72 × (P + 1)
    fp16 bytes   = 1280 × rows + 72 × (P + 1)

| Total positions | Packed rows | Decode index workspace | Packed sum | FP16 sum |
|---:|---:|---:|---:|---:|
| 131,072 | 115 MiB | 9 MiB | 124 MiB | 409 MiB |
| 262,144 | 230 MiB | 18 MiB | 248 MiB | 818 MiB |
| 1,048,576 | 920 MiB | 72 MiB | 992 MiB | 3,272 MiB |

Rounded to nearest MiB. These are policy estimates for one context, excluding
local rings, page granularity, saved states, other slots, draft features,
prompt scratch and model weights. FP16 also changes rounding. See the
[precision notes](basalt/docs/precision/deepseek41.md) for what upstream
actually tested. Doubling a context can still increase search work, prompt
chunks and I/O substantially. Measure new tokens processed and previously
reused tokens separately. Leave generation room inside each total limit.

## Optional checkpoint experiment

Keep the native reference and choose the serving configuration independently.
The [optional launch edit](startup/README.md#optional-launch-time-abliteration)
uses Piecrust's directions on the staged native pack. No alternate checkpoint
is required. Other publishers describe different changes to 1214. [Audnai](https://huggingface.co/audnai/DeepSeek-V4.1-Flash-1214-abliterated)
reports attention output changes in layers 14–39.
[mrfakename](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated)
reports attention and shared-expert changes across all 40. These are author
claims. Neither compatibility nor equivalent quality has been tested here.

For a full alternate checkpoint, treat the variant as a separate input at the [checkpoint
conversion boundary](basalt/docs/model-file/deepseek.md#deepseek-native-pack).
Check config, tensor shapes, scales, tokenizer, vision and MTP contents
against the pinned original. Use the same converter and packing options,
separate hashes and isolated session caches. An adapter for another runtime
does not establish Basalt compatibility. Even unchanged router and expert
weights can receive different hidden states. Recheck routing frequency,
draft acceptance, output length, reasoning termination, tool formatting,
retrieval and latency. Do not mix those results into engine speedups.
