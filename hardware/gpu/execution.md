# SM execution, residency and instruction costs

## Budget the launch

Use [CUDA Programming Guide tables 33–35, 12.x column](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html). The [Blackwell Tuning Guide §1.4.1.1](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) conflicts with those tables on **two** limits. It gives 32 blocks and 128 KB shared per SM. The capability appendix gives **24 blocks and 100 KiB shared per SM**. Its 128 KiB figure is for the combined data cache. The [Server Edition inventory](https://sleeplessbeastie.eu/2025/11/27/how-to-use-nvidia-container-toolkit-with-docker/) corroborates the memory figure. [An SM 120 RTX 5090 NVBench report](https://github.com/NVIDIA/cccl/issues/8901) corroborates both. Use the appendix for design and verify with the actual runtime.

| Resource | 12.x specified maximum or choice |
|---|---|
| Grid shape in blocks | x ≤ 2³¹ − 1, y and z ≤ 65,535 each |
| Block in threads | x and y ≤ 1,024 each, z ≤ 64, total ≤ 1,024 |
| SM | 24 resident blocks, 48 warps of 32 lanes, 1,536 threads |
| General-purpose registers | 65,536 × 32-bit per SM, 65,536 per block, 255 per thread |
| Shared portion of 128 KiB unified cache | 0, 8, 16, 32, 64 or 100 KiB |
| Per block shared | 48 KiB ordinary limit, 99 KiB total with dynamic opt-in |
| Per thread local address space | 512 KiB, backed by device memory |

For a first upper bound, let T be threads per block, W = ceil(T / 32), R registers per thread, S total shared bytes per block **including** runtime reservation. Ignore terms with a zero denominator. Before allocation rounding and subpartition constraints,

```text
blocks/SM ≤ min(24, floor(48/W), floor(65536/(32 W R)), floor(102400/S))
resident warp fraction ≤ blocks/SM × W / 48
```

With 256 threads and 64 registers/thread, the raw register ceiling is 4 blocks (32 warps). At 65 registers it is 3 blocks (24 warps). If each block also uses 36 KiB shared, both variants fit at most 2 blocks. Saving one register there cannot buy residency. With 32 threads, even a weightless block stops at 24 resident warps. With 1,024 threads, 65 registers/thread exceeds the block budget entirely. At 188 SMs, 2 blocks/SM, 377 equal-duration blocks, an idealized last wave runs only one block. Real scheduling overlaps unequal completions.

Read `cudaFuncGetAttributes` for `numRegs`, `sharedSizeBytes`, `localSizeBytes` and `maxThreadsPerBlock`. Check `cudaDeviceProp::reservedSharedMemPerBlock`. For dynamic opt-in set `cudaFuncAttributeMaxDynamicSharedMemorySize` to the required **dynamic** bytes, with static + dynamic within the opt-in total. The preferred carveout is a hint. Ask [the occupancy API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html) for `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and the inverse `cudaOccupancyAvailableDynamicSMemPerBlock`. Use cluster APIs for clustered launches. Compare against Nsight Compute Launch Statistics and Occupancy for the actual cubin. Treat register allocation quanta from older chips as unverified. Sweep one variable at a time around discontinuities and retain actual allocated counts, including spills.

## From resident warps to issue

The [GB202 SM diagram and v1.1 INT32 clarification, figures 5–6](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=10) show four subpartitions. Each has a local instruction cache, scheduler and dispatch, 16,384 32-bit registers, 32 unified FP32/INT32 lanes, tensor, load/store and special-function resources. Integer and FP32 work can compete for the same lanes. Avoid adding independent peak rates. Address generation, data conversion and predicate masks consume real instructions. A uniform value may use a uniform register and uniform instruction path. Verify the generated operands rather than deriving this from C++ types.

A resident warp may be waiting for operands, a barrier or a free pipeline. An eligible warp may still lose an issue opportunity to another warp. Start with low issue activity and few eligible warps. [Nsight Compute's scheduler and warp-state definitions](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) attribute sampled dependency stalls to the waiting consumer. Trace back to the producing instruction.

| Signal | Hypothesis | Controlled variation |
|---|---|---|
| Long scoreboard | Outstanding L1TEX path, including a possible spill | Move independent loads earlier, reduce live arrays, compare local sectors and SASS |
| Short scoreboard | Shared dependency or another short-latency producer | Change pitch, compare excessive wavefronts and dependent math |
| LG / MIO throttle | Issue queue pressure on memory operations | Combine adjacent operations at legal alignment, compare instruction count |
| Barrier | Unequal work before rendezvous | Balance partitions while retaining the same synchronization |
| Math pipe throttle | Contention on one execution path | Mix independent instruction classes and measure each class alone |
| Many eligible but unselected warps | Existing parallelism covers latency | Test more per-thread reuse with fewer warps |

Thread IDs linearize x first. Group similar work into warps and inspect active-lane counts, predication and branches. A predicated instruction can occupy an issue slot even if few lanes contribute. [Independent thread scheduling and warp intrinsics](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#warp-shuffle-functions) require explicit participation. Compute a ballot in a converged parent group before a branch. Every named, live participant must execute the corresponding collective with that mask. A shuffle source must itself participate. A sparse mask does not compact lane IDs. For reductions, keeping a full warp with neutral values often simplifies the proof. A shuffle exchanges registers. Use `__syncwarp(mask)` for a warp's shared-memory handoff and a block barrier for cross-warp handoff.

## Reverse engineering that can inform a test

An [independent SM 120 instruction study, chapter 5](https://zartbot.github.io/micro_arch/nvidia/sm_120/05_instruction_level_characterization.html) on **RTX PRO 5000** reports single-warp dependent-chain minima around 2 cycles for IADD3, 4 for IMAD and FFMA, and 9 for high-part unsigned multiply. These are experimental leads. Its FP64 execution-unit interpretation conflicts with NVIDIA's diagram. Even its quoted full-warp DFMA rate of 0.0625 warp instructions/cycle/SM corresponds to 2 scalar results/cycle at 32 lanes, consistent with the published 1/64 ratio. Avoid inferring physical unit count from lane masking.

To reproduce, use runtime inputs and an observable checksum from every lane. Compare unrolled lengths 32, 64, 128 and 256, fitting elapsed SM cycles against **disassembled instruction counts**. Keep the final dependent result ahead of the stop read in SASS. Reject runs with reassociation, folded constants, spills or clock reads moved across the chain. Compare one recurrence against 2, 4 and 8 independent accumulators per lane, then scale warps and blocks. Report warp instructions/cycle, active scalar results/cycle and FLOP separately. `clock64()` includes descheduling. Compare medians and low percentiles under stable clocks.

For register reuse and bank hypotheses, vary operand reuse and live-range overlap while holding nominal work fixed. Check actual physical operand numbers and instruction encodings. Also sweep loop unrolling with constant total work to expose instruction cache pressure. A speed change accompanied by reordered instructions or an occupancy transition cannot isolate a bank conflict.
