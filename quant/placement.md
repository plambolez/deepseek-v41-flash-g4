# Where the decoder might fit

This historical model predates the [measured CUDA and engine results](fast/results.md).
[placement.py](placement.py) uses the [G4 trace](results/g4.json) and
the real per-matrix sizes collected on C4N. [Full estimate](results/placement.json).

## Recommendation

Try the higher-cost codec on the GPU. Keep a direct MXFP4 dot on the CPU.
A short CUDA experiment can reject this idea before another large build.
The current CPU entropy path fell to [6.8 tokens/s](README.md) even after
the worker fixes. Simply keeping the next 1,024 CPU experts uncompressed
according to the existing profile would take another 2.05 GiB and covered
only 12.0% of CPU decode selections in these fixtures. This fraction depends
on the workload.

1. For the AMD EPYC 9B45, prepare adjacent blocks together for AVX-512
   VNNI. Keep their 4-bit mantissas intact. Separate the exponents into
   a bit plane with rare exceptions. The [compact4 test](cpu.md) is a
   first CPU speed check. This still needs actual G4 gate/up and down tests.
2. On the RTX PRO 6000, keep compressed experts in VRAM. As soon as route
   IDs are known, restore only the selected GPU experts and run the native
   GPU kernels. CPU and GPU experts operate on the same input and can
   overlap until their outputs are summed.
3. Precompute expert placement, symbol models, stream boundaries, offsets
   and layouts when producing a versioned artifact. Repack from the pinned
   reference whenever a hardware choice changes. Test native arithmetic
   first. Keep a separate numerical-equivalence option that merges signed
   zeros only if the GPU results validate it.

## Memory estimate

The earlier GPU archive measurements were **sizes** from encoding each
matrix on CPU. For this estimate, keep the same per-layer popularity
order as Basalt, charge 256-byte alignment per matrix and the directories
on each side. Compare to the lowest free memory sampled in the exact
diagnostic run. Reserve 112,803,840 bytes for six expanded GPU experts
during decode. Small indexing allocations, fragmentation, changed CUDA
workspace and longer contexts can reduce the remaining margins.

| GPU count per layer | GPU encoding | Host GiB | GPU GiB | Estimated host left | Estimated GPU left |
|---:|---|---:|---:|---:|---:|
| 131 | Bit-exact | 168.13 | 81.26 | 1.81 | 1.96 |
| **132** | **Bit-exact** | **167.46** | **81.88** | **2.48** | **1.34** |
| 133 | Bit-exact | 166.80 | 82.50 | 3.14 | 0.72 |
| 132 | Merge zeros | 167.46 | 79.36 | 2.48 | 3.86 |
| 132 | Merge zeros, first 24 native | 167.46 | 81.74 | 2.48 | 1.48 |

All figures in the last two columns are GiB. The first row falls below
the guest's observed 2 GiB host floor. The 132 case leaves little room
for additional host demand. For prefill the memory plan would have to
reuse existing double-buffered staging space or restrict launch size.
A full prefill launch can contain 32 experts. The six-slot estimate
only covers decode.

## Work backward from 30–35 tokens/s

Count full intervals, including stalls between consecutive entries into
layer zero. The two native RAM controls averaged 27.82 ms. At unchanged
placement the additional time available is 5.51 ms at 30 tokens/s or
0.75 ms at 35. The even CPU decoder added 124.91 ms.

For each of 1,360 layer visits in the counting trace we know all six IDs.
The model uses the median measured CPU and GPU durations at each number
of routed experts. Take the larger of CPU and GPU time at each visit.
Add the **change** in this maximum to the observed native period. This
retains overhead outside the overlap window and penalizes GPU-heavy layers
where little CPU work can hide reconstruction. Moving from 114 to 132
GPU homes changes the average from 94.12 to 106.76 GPU hits per step.
Without a GPU decode cost the model estimates 26.15 ms at the new split.

| Assumptions for 132 exact GPU homes | 30 tokens/s | 35 tokens/s |
|---|---:|---:|
| CPU at native speed, negligible fixed launch cost | 163 µs per expert, 115 GB/s | 92 µs, 204 GB/s |
| CPU 10% slower and 10 µs extra per nonempty GPU batch | 147 µs, 128 GB/s | 50 µs, 374 GB/s |

GB/s means **reconstructed native bytes** per second. These are thresholds,
not forecasts. The calculation approximates GPU time as linear in expert
count after one launch. Actual small batches may use the GPU poorly. Use
batch timings for one through six selected experts in place of that model.
The short trace cannot represent a long reasoning workload. Prefill speed,
first visible output and end-to-end memory safety need separate checks.

## Repacking for a warp

The [current codec](vector_ans.hpp) uses 32 independent rANS states and
two parallel groups of 16 lanes on CPU. The 32-state structure suggests a
CUDA warp. NVIDIA's [fixed-function engine](https://docs.nvidia.com/cuda/nvcomp/decompression_engine_faq.html)
does not list this RTX PRO GPU or rANS. Plan on programmable SMs. Meta's
[DietGPU](https://github.com/facebookresearch/dietgpu#performance) reports
250–410 GB/s for byte-oriented ANS on A100 for sufficiently large inputs.
It assigns 4 KiB segments to warps. Our device, symbol model, segment
lengths, output packing and number of concurrent jobs differ. That result
justifies a test, without establishing our speed.

One native block holds 32 FP4 codes in 16 bytes plus an exponent.
The [paired-symbol probe](pairs.cpp) trains one distribution per context
over bytes. A lane reconstructs both nibbles of one byte with a single
state update. A warp produces two blocks per step. The decoder still
needs the two exponents, context bits and a shared refill position.

Four sampled CPU experts trained the tables. Eight others, 283,115,520
weights in total, were tested at five restart settings in each mode.
The scalar implementation counted emitted words, state and index bytes,
bit planes, exceptions and padding, then compared every reconstructed
code against the reference. No device kernel was timed.
[Paired measurements](results/pairs.jsonl) use zero in the group-length
field for the older variable-length 16-row grouping.

| Blocks per group | Independent warps per expert | Bit-exact sample bpw | Estimated GPU GiB left at 132 |
|---:|---:|---:|---:|
| 2,048 | 540 | 3.76790 | 1.33 |
| 1,024 | 1,080 | 3.78058 | 1.06 |
| 512 | 2,160 | 3.80599 | 0.51 |
| 256 | 4,320 | 3.85676 | −0.60 |

The existing 32-state stream cost 3.76756 bpw on those same eight experts.
The last column applies the **sample delta** to the GPU complement. The
sample came from CPU routes and can misestimate that delta. Smaller groups
improve parallelism at the cost of more restart state. Full warp occupancy
is not guaranteed by the number of groups. See the [GPU reference](../hardware/gpu/README.md)
and [NVIDIA tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html).

Start with 1,024 and 2,048 blocks, then test 512 if the small batches have
too few independent warps. Capture batch p50 and p95 on rotating weights
larger than L2. Compare restored bytes independently before timing. Include
launch latency and final layout writes. Recalculate the per-layer maximum
using actual GPU times and measured CPU compact-dot speed before spending
on a complete artifact. A deployment decision requires parity, no expert
spill and sustained target speed on representative held-out prompts.
