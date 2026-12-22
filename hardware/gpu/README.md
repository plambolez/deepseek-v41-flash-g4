# RTX PRO 6000 Blackwell Server Edition at instruction level

Start with the exact SKU. The [G4 shape table](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines#g4-machine-types) assigns one GPU to `g4-standard-48`. NVIDIA's [MIG device table](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html) explicitly identifies the Server Edition as **GB202, compute capability 12.0**. Its support for up to four hardware instances establishes a board capability. A guest needs its own inventory before applying full-device numbers. Check the visible device in the same process environment, context and partition used for timing.

- [SMs, occupancy and instructions](execution.md) covers the resource budget, issue, stalls, warp correctness and dependency experiments.
- [Memory hierarchy](memory.md) follows a warp request to DRAM, with sector arithmetic, bank layout, caching, contention and translation tests.
- [Asynchronous movement and clusters](async.md) covers LDGSTS, TMA, transaction barriers, remote shared memory and a multi-GiB allocation surprise.

Throughout these chapters, *specified* refers to the linked architecture or programming contract, *reported* to measurements or inventory outside this project, *calculated* to the arithmetic shown, and *test* to a proposed experiment. No G4 observations are asserted here.

## Establish the hardware boundary

| Evidence | Quantity | Interpretation |
|---|---|---|
| [NVIDIA Server Edition specifications](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) | 24,064 CUDA cores, 188 RT cores, 120 TFLOP/s single precision, up to 600 W configurable | Product peaks. Query the enforced power limit and actual clocks. RT units do not add FP32 issue slots. |
| Same SKU, same specification | 96 GB GDDR7 with ECC, 512-bit, 1,597 GB/s, PCIe Gen 5 | Device memory and PCIe have separate controllers and bandwidth budgets. Use CUDA byte counts for allocation. |
| [RTX Blackwell PRO whitepaper v1.1, figs. 3–6 and appendix A](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=9) | Physical GB202 topology. 12 graphics processing clusters (GPCs), each with 8 texture processing clusters (TPCs), each with 2 SMs. 16 × 32-bit memory controllers. | **192 physical SM positions**. The paper covers workstation products. Its die diagram describes the common chip, while enabled counts, memory speeds and thermals can vary. |
| Calculated from die and SKU | 24,064 / 128 = **188 SMs**, hence 752 fifth-generation Tensor Cores at 4/SM. | Four fewer SMs than a complete die. This does not identify which SMs are disabled, their arrangement, or a block-to-SM mapping. |
| [External Server Edition inventory, PyTorch device properties, driver 580.65.06](https://sleeplessbeastie.eu/2025/11/27/how-to-use-nvidia-container-toolkit-with-docker/) | 188 SMs, 134,217,728 B L2 (128 MiB), 102,400 B shared/SM, 101,376 B opt-in shared/block, 1,536 threads/SM | Cross-check those quantities in the guest. The reported cache size is capacity, separate from the effective footprint at a given hit rate. |

Distinguish the architecture family from a feature list. The [CUDA compute capability appendix, tables 32–36](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) gives 12.x TMA, clusters and distributed shared memory. It lists DPX as multiple instructions and omits FP64 and INT4 from Tensor Core input types for 12.x. The GB202 whitepaper mentions minimal FP64 tensor hardware for compatibility. For code generation use the CUDA target and per-instruction PTX requirements, then check SASS. A diagram does not define a callable fast path. B200/GB100 (10.0) HBM, memory size, NVLink, shared-memory size and cluster limits cannot be substituted here. The RTX 5090 shares CC 12.0 but even its L2 differs ([96 MiB reported](https://github.com/NVIDIA/cccl/issues/8901)).

## Three useful calculated bounds

1. **FP32.** 188 × 128 × 2 = 48,128 scalar floating-point operations per chip cycle if every lane performs a multiply-add. The quoted 120 TFLOP/s implies roughly 2.49 GHz under that assumption. This calculation recovers an effective frequency from a rounded peak. It predicts neither boost clock nor an application rate. The [non-tensor FP32:FP64 ratio](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) of 64 to 1 implies about 1.875 TFLOP/s FP64 at the same clock.
2. **Off-chip.** 1,597 × 8 / 512 ≈ 24.95 Gbit/s per pin of nominal data rate. Multiplying by the DDR factor again double counts. One complete 1 GiB read at this rate takes about 672 µs. A device copy touches both source and destination, about 1.345 ms for 1 GiB at the same aggregate rate with both legs reaching DRAM. ECC support by itself specifies no fixed percentage to deduct. Record ECC mode, clocks, copy direction and cache state.
3. **Crossover.** 120e12 / 1.597e12 ≈ 75.1 useful FP32 operations per DRAM byte to intersect those two peaks. A triad `z[i] = a*x[i] + y[i]` with FP32 arrays, scalar coefficient, no reuse or extra transactions has 2 FLOP / 12 B. Its corresponding memory bound is ~266 GFLOP/s. Count conversions, integer address work and synchronization separately. Build new roofs for observed bandwidth, the actual operation mix and L2-resident data.

Use the larger of independent time bounds when estimating a perfectly overlapped lower bound. Add serial dependencies along the critical path. For example, a consumer waiting on a dependent pointer load cannot spend those same cycles executing the next load in that chain.

## Make measurements portable

Capture CUDA device properties, kernel resource use, clocks, power cap, driver and compiled target alongside the exact test. Include a cold run and warm runs after temperature settles. [NVIDIA System Management Interface](https://docs.nvidia.com/deploy/nvidia-smi/index.html) documents clock event reasons, supported queries and power readings. Log the SM and memory clocks separately. A slow shift in clock under sustained ALU work can look like a pipeline limit. A transient first-launch allocation can look like a smaller GPU. A sample from board telemetry can span many kernel launches. Keep timing without a profiler as the control.

The unknowns worth preserving are the enabled physical placement, per-opcode initiation intervals, scheduler assignment, register banking and allocator rounding, L2 replacement and mapping, translation reach, queue capacities and sustained clocks. Treat fits to these parameters as models with explicit tests. Source-level correctness must survive other placements and legal schedules.
