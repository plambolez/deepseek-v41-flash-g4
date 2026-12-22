# Following a token through Basalt on a single G4

The earlier walkthrough cites [2773fd4](https://github.com/jesdga95/basalt/tree/2773fd4cb31250a05cdabae04873f74edb2360bb).
The [vendored 0.10.0 snapshot](basalt/README.md#changes-for-single-g4-inference) lacked upstream history. This walkthrough covers the 1214 native MXFP4
pack, Linux x86-64, a single discrete SM120 card, and one foreground user.
This is a set of testable predictions. The [G4 transfer timings](cloud/README.md#first-spot-run) cover storage and memory. For the actual request path see [startup](startup/README.md).

## Start with the price of a miss

The [1214 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json)
has 40 layers with 384 routed experts per layer and six choices per token.
One expert has three matrices (gate, up, down). Basalt stores 32 MXFP4
weights in 17 bytes including the scale. See [block definition](basalt/include/basalt/ggml/ggml_common.h#L156)
and [layout](basalt/src/kernels/cuda/iq_kernels.cu#L297).

    one expert = 3 × 5120 × 2304 × 17 / 32 = 18,800,640 bytes
               = 17.9296875 MiB
    all routed experts = 40 × 384 × 17.9296875 MiB = 268.9453125 GiB
    one additional expert per layer = 717.1875 MiB

That last number is useful when an allocation changes by a few hundred MiB.
Check whether the actual home count per layer changed. The 269 GiB excludes
attention, shared weights, the drafter, Engram, buffers and runtime overhead.
It leaves only about 7 GiB of the optimistic 276 GiB combined capacity for
everything else. The native layout can spill experts to disk. The
[FMX1 build](quant/fast/kernels.md) decodes compressed weights on
the GPU and keeps all routed experts in host or device memory.

At the [published 2,500 MiB/s aggregate read limit](https://docs.cloud.google.com/compute/docs/disks/local-ssd),
one full uncached expert consumes 7.17 ms of bandwidth. With plain decode,
40 × 6 gives 240 routed selections per token. Assuming one physical read per
miss, no other I/O and sustained peak bandwidth, the following are ceilings.

| Target | Full expert reads per second | Average reads per emitted token | Share of plain selections |
|---|---:|---:|---:|
| 5 tok/s | 139.4 | 27.89 | 11.62% |
| 10 tok/s | 139.4 | 13.94 | 5.81% |
| 20 tok/s | 139.4 | 6.97 | 2.90% |

For example, 15 distinct disk misses per plain token already exceed the
10 tok/s budget. Even a fast GPU cannot recover that bandwidth. Conversely,
a small fraction of experts on disk can work if the router seldom selects
them. The fraction of model bytes on disk cannot tell us the miss rate.
Engram traffic, alignment, queue depth and latency reduce the budget.
Speculation changes the denominator, so use disk bytes per **emitted** token.

## Walk through the code

### 1. First token after launch

[Service startup](basalt/serve/service_load.py#L40) can accept HTTP requests
while a background thread loads the engine. A listening port can therefore
precede a usable model by a large margin. Record process start, first HTTP
accept, load completion, prompt start and first nonempty streamed content
separately. Do not double count waiting time when a request arrives during load.

[Model planning](basalt/src/models/deepseek41/memory_plan.cpp#L58) accounts
for weight placement, optional Engram residency, the drafter and KV floor.
[Model load](basalt/src/models/deepseek41/model.cpp#L128) and
[expert placement](basalt/src/core/expert_tier_ram.cpp#L20) build work for the
[loader](basalt/src/core/loader.cpp#L537). The [shipped profile](basalt/src/models/deepseek41/adapter.cpp#L40)
ranks 40 × 384 experts. A separate ranking covers DSpark.

Use the actual bytes read, not the entire pack size, for the cold-start floor.
For example, reading 240 GiB locally at peak takes 98.3 s. This example
excludes image preparation, remote storage and provisioning. If the measured
load is close to its byte floor, faster parsing has little room to help.
If far away, separate I/O gaps from host allocation, pinning and GPU copies.

### 2. Prompt processing and a second service

[Session::prefill_chunk](basalt/src/models/deepseek41/session_prompt.cpp#L6)
checks whether the stored state can resume, rewinds and flushes features.
The [prompt policy](basalt/src/models/deepseek41/prefill_plan.hpp#L30) distinguishes
very short prompts (12 tokens) and short prompts (2,048 tokens). Long
prompts use [chunked execution](basalt/src/models/deepseek41/prefill.cpp).
Check the [dispatch](basalt/src/models/deepseek41/prefill_ffn.cpp#L239)
before attributing any gain to the [read-ahead ring](basalt/src/models/deepseek41/prefill_ffn_ahead.cpp#L330).
On the native path the first layer needs a tier and at least 50,000
token–expert pairs. That means 8,334 tokens at top-six. A 16,384-token
chunk qualifies, an 8,192-token chunk or 4,096-token serving slice does
not. Log actual first-layer T, whether start_ahead succeeded and how many
layers ran. A large context setting does not guarantee large chunks.

The ahead list scans all file-only experts of the participating layers
before knowing which ones will be used. For each GiB actually reread per
chunk, budget at least 410 ms of aggregate disk time per chunk. Compare
planned reads with routed IDs, repeated reads and exposed wait across
chunks. A full 240-piece pinned ring can itself consume about 4.20 GiB
of payload, equivalent to six experts per layer across the model.
The ring recycles a buffer only after its GPU copy finishes. Reusing it early
would overwrite input while CUDA can still be reading it.

On the first chunk the session calls [forget_tier_use](basalt/src/models/deepseek41/session_prompt.cpp#L402).
That [zeros lookup counts](basalt/src/core/expert_tier_lookup.cpp#L126).
It does not evict every resident expert or erase the conversation. The
[model policy](basalt/src/models/deepseek41/model.cpp#L44) sets a 256-token
half-life and a promotion margin of two. A same-topic follow-up and a
service switch can therefore start with different useful weights even
when both start with zeroed counts.

Compare A → A follow-up against A → B → identical A follow-up, using separate
conversation histories. Record prefix tokens reused, first 32 generated
tokens' file reads and p95 gaps. If reuse drops, investigate conversation
state before changing expert eviction. If reuse holds but misses spike,
inspect the [per-expert map](basalt/src/models/deepseek41/session_state.cpp#L101).
The [map interface](basalt/include/basalt/core/expert_tier.hpp#L434) starts counting
when first called. Prime it before measuring. I found profile loading for
DeepSeek, but the periodic profile writer in this revision is under
[Qwen](basalt/src/models/qwen4exp/serve/tier_profile.cpp). Avoid assuming
automatic DeepSeek persistence from the general CLI help.

### 3. Decode one layer

Read [session_step.cpp](basalt/src/models/deepseek41/session_step.cpp#L70)
beside [routed_run](basalt/src/models/deepseek41/ops_kernels_routed.cpp#L329).
Engram row IDs are known from token history and can be requested early.
The selected expert IDs depend on the current layer's router. The shared
expert can run while the host locates the routed experts.

    router IDs available
      ├─ GPU resident experts ───────────────────────────┐
      ├─ CPU resident experts ─────────┐                 │
      └─ disk misses → RAM ────────────┴─ CPU miss work ─┤
                                                         └─ weighted sum

The [lookup](basalt/src/core/expert_tier_lookup.cpp#L128) starts
[whole-expert refills](basalt/src/core/expert_tier_plan.cpp#L699) into
victim slots. The CPU pool starts with ready experts. At the
[join](basalt/src/models/deepseek41/ops_kernels_routed.cpp#L565), the host
finishes that batch, waits for outstanding reads and starts a second CPU
batch for the misses. The GPU waits for the required rows before summing.

A simplified layer model from route availability is

    max(GPU work, max(ready CPU work, disk batch) + CPU work on misses)

This omits launch, synchronization and transfer overhead. A 7 ms read hiding
behind 9 ms of CPU work adds no exposed read wait in this model. The same
read behind 2 ms leaves 5 ms exposed. Time the remaining wait and the second
CPU batch separately. Summing CPU and GPU profiler times overstates latency.

### 4. A switch that changes the execution path

[ExpertTier::open logic](basalt/src/core/expert_tier.cpp#L559) opens the
reader when file homes and RAM coverage are both positive. In
[fetch_impl](basalt/src/core/expert_tier_lookup.cpp#L675) the key guard is

```cpp
if (s_.diag_tier_frozen || reads_.is_open()) return 0;
```

Even a layer with **zero current misses** skips immediate PCIe fetch when
the reader is open. This also applies to the windowed fetch path. The
[background promotion](basalt/src/core/expert_tier_lookup.cpp#L831) path
is separate. A zero bus-copy counter can coexist with PCIe traffic.
Do not remove the guard casually. A refill can recycle a RAM slot while
an asynchronous DMA transfer is still using it. Any experiment must first
prove source lifetime through copy completion and account for contention.

The [reader](basalt/src/core/file_reads.cpp#L14) uses 1 MiB pieces, depth
32 and eight reader workers. [Linux](basalt/src/platform/direct_file_posix.cpp#L373)
tries O_DIRECT. [Alignment checks](basalt/src/core/file_reads.cpp#L100)
decide if data can land directly in its RAM slot or needs staging. One
17.93 MiB expert supplies about 18 pieces. Inspect actual queue depth,
fallbacks and time waiting for the slowest piece before adding workers.
The small Engram lookups follow a different path.

### 5. SIMD, CUDA and speculative decoding

Distinguish permanent homes from reclaimable GPU copies when reading
the logs. The [model](basalt/src/models/deepseek41/model.cpp#L52)
also supplies 40 layer weights for [eligible slot allocations](basalt/src/core/expert_tier_ram.cpp#L415).
The shipped profile ranks experts within layers. A different ranking and
a different number of slots per layer are separate experiments. For one
user, compare routing on coding, prose and tool returns. Fit on earlier
sessions and replay held-out sessions in order. Compare missed bytes and
p95 layer waits at equal memory, including the first turn after a switch.
A static popularity estimate cannot capture eviction or promotion cost.

The CPU already has [AVX-512 gate/up](basalt/src/kernels/cpu/native_expert.cpp#L492)
and [down](basalt/src/kernels/cpu/native_expert.cpp#L552) dispatch. Check
the selected path and guest CPU topology before tuning worker count. More
threads can saturate memory bandwidth and delay reader threads. Compare
automatic placement with smaller pools on the same VM and same prompt.

The [single-token GPU call](basalt/src/models/deepseek41/ops_kernels_routed.cpp#L518)
passes its hit count as both capacities. With six choices that call cannot
pass the [eight-entry asynchronous copy threshold](basalt/src/kernels/cuda/iq_kernels.cu#L481).
Optimizing that branch alone would miss this plain decode call. The
[window path](basalt/src/models/deepseek41/ops_kernels_routed.cpp#L39) groups
repeated expert IDs across rows. DSpark may amortize a weight read, or fetch
experts for rejected rows. [Default drafting](basalt/src/models/deepseek41/adapter.cpp#L110)
depends on the pack. Compare [plain decode and capped windows](basalt/docs/models/deepseek41.md#drafting)
using `--spec 0`, the default and `--spec 3` on the same pack. Log the
expert placement each time because drafter memory can displace experts. Track emitted tokens per window and physical
reads per emitted token together.

## Order of experiments

1. Capture the startup placement, actual free RAM/VRAM, build revision,
   driver, CPU topology, visible SIMD features and background disk traffic.
   Start at one active request. Keep lossy routing disabled.
2. Run plain decode first. Compare a cold prompt with a warm follow-up.
   Use [tier counts](basalt/src/core/tier_reports.cpp#L9) as interval deltas.
   File lookups are a subset of CPU lookups. The [refill counter](basalt/src/core/expert_tier_plan.cpp#L720)
   counts blobs, and neither counter measures physical bytes. Sample one
   block-device layer only to avoid counting both RAID and member reads.
3. If reads approach the byte ceiling, prioritize reducing misses. If
   bandwidth is low but read waits are high, examine per-layer latency and
   staging. If CPU joins dominate, test worker count before editing SIMD.
   If resident GPU work dominates, profile the actual grouped kernel.
4. Repeat with DSpark and the A/B service interruption. Alternate conditions
   A-B-B-A with equal warm-up and reset state between independent trials.
   Report distributions across repetitions and record any preemptions.
5. Exercise real 128K and 256K histories separately from merely raising
   the context limit. Record time to first content, prefill rate, p50/p95
   token gaps, output rate, memory peaks and bytes per output token.
   Keep quality evaluation and confidential-compute setup separate.

## Reading a benchmark

Use one engine for the first two-connection test. Two processes duplicate
weights. In [one engine](basalt/docs/models/deepseek41.md) two active slots
can share an expert lookup while retaining their own attention state.
Measure how many distinct (layer, expert) pairs the combined windows touch.
Shared routes can amortize loads. Disjoint routes can lengthen the
foreground user's wait even if aggregate tokens/s improves.

Save raw timestamps from enqueue through first content and final token.
Separate reasoning from visible content and client chunk gaps from engine
token gaps. Draft windows can emit several tokens in a burst. Include
prompt tokens submitted, reused and computed, output count, stopping
reason, active slots, queue time, placement, refills, device bytes and
peak memory. Report distributions by workload and context, with trial
counts. Keep a fixed greedy comparison for debugging and a separate run
at normal sampling for DSpark. Seeded and unseeded sampling can choose
different drafting paths. Use [quality checks](basalt/docs/precision/quality-suite.md)
alongside long-context retrieval and tool-call validity. Placement changes
can change rounding, routing and text, so compare matched token traces
when isolating a kernel.

## Local verification

These four tests passed on the local arm64 Mac with c++ and C++20. Run from the
Basalt checkout. These cover policy and row decoding. They exercise neither
CUDA nor actual storage throughput.

```bash
for source in src/models/deepseek41/{context_policy,prefill_plan,engram_rows}_test.cpp tests/core/tier_policy_test.cpp
do
    c++ -O2 -std=c++20 -Iinclude -Isrc "$source" -o /tmp/basalt-host-test && /tmp/basalt-host-test || break
done
```
