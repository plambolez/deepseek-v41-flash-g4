# G4 low-level engineering reference

**Scope as of 2026-12-20** · [Google Cloud g4-standard-48](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines#g4-machine-types), Linux x86-64, one [RTX PRO 6000 Blackwell Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/), GB202, CUDA compute capability 12.0, AMD EPYC 9B45. The [machine overview](../G4.md) owns the guest inventory and local measurements. These chapters cover mechanisms, applicable contracts, source-level implementation choices and ways to test them independently of a workload.

**Evidence boundary.** We built and disassembled SM 120 code offline. We have no execution results from a G4 in this study. Vendor specifications, externally reported hardware observations, our own compiler observations, source inspection and calculated bounds are identified where used. Proposed experiments describe open questions. An undocumented queue size, address hash or scheduling rule stays unknown when the evidence cannot isolate it.

## Where to start

| Engineering question | Evidence and procedure |
|---|---|
| Which Blackwell is this? | [Board, die, resources and ceilings](gpu/README.md) · [SM occupancy and instruction timing](gpu/execution.md) |
| Why does a warp move more bytes than expected? | [Sectors, banks, L2, atomic contention and translation](gpu/memory.md) · [LDGSTS, TMA, barriers and clusters](gpu/async.md) |
| Does a low-bit operation have a fast path? | [Instruction matrix](arithmetic/README.md) · [Representations and conversion](arithmetic/formats.md) · [Scale and fragment layout](arithmetic/fragments.md) · [CUTLASS, cuBLASLt and sparsity](arithmetic/kernels.md) |
| Which code actually runs? | [NVCC targets, PTX, SASS and our disassembly results](cuda/compiler.md) · [Source studies at pinned revisions](implementations/README.md) · [Five concrete SM 120 kernel designs](implementations/kernels.md) |
| Why is a transfer or kernel waiting? | [Streams, graphs, launch, allocation and IPC](cuda/README.md) · [PCIe, DMA, mapping, unified memory, GDS](interconnect/README.md) |
| What can the host do efficiently? | [Platform and virtualization](host/README.md) · [Zen 5 SIMD and optimized C++](host/zen5.md) · [Linux scheduling and pages](host/linux.md) · [Storage, io_uring and fio](host/storage.md) |
| How can we establish the answer? | [Build, run and record synthetic tests](probes/README.md) · [Correctness, profiling, statistics and unresolved hardware questions](measurements/README.md) |

## Findings worth checking before writing a kernel

1. **The documentation conflicts on residency.** The [capability tables and external evidence](gpu/execution.md) support 24 blocks and 100 KiB shared per SM. The Blackwell tuning guide gives larger numbers. Use `build/gpu info` on the intended device and check the actual kernel with the occupancy API.
2. **PTX names can hide substantial work.** In [our CUDA 13.0.88 build](cuda/compiler.md), one signed INT4 warp operation expanded into two INT8 MMA sites and supporting instructions. The tested block-scaled E2M1 form compiled to an OMMA instruction. An architecture-specific shorthand also triggered a failing baseline pass. The [Makefile](Makefile) uses explicit compatible targets.
3. **Kernel loading can consume memory before meaningful work starts.** A [CCCL incident on this SKU](gpu/async.md) traced a multi-GiB difference to a cluster-space copy path. Capture free memory before module load, after load and after the first launch. Reproduce with the installed driver and headers.
4. **Byte counts change at every boundary.** A strided load has useful bytes, sectors and link traffic. A file read has requested bytes and completed device sectors. A cuFile call can fall back to host staging. The [PCIe and GDS guide](interconnect/README.md) explains how to distinguish these paths.
5. **Architecture labels leave room for different designs.** [The source comparisons](implementations/kernels.md) show how implementations reuse earlier warp instructions, split producers from consumers, pipeline metadata independently and preserve numerical order. Their cutoffs are evidence about those revisions. Validate them before adopting them on G4.

## Reproduction status

From this directory run `make check` with a C++17 compiler and Bash. With CUDA 13.x installed, `make inspect` builds the probes and writes disassembly under `build/` without requesting any GPU. On x86-64, `make x86` builds the guarded CPU FMA test. See the [runbook](probes/README.md) before executing on a shared machine.

| Check | Result in this study |
|---|---|
| CPU stream and dependent cycle, invalid arguments, FP4 host packer | Passed on Apple Silicon with Apple Clang and on Linux AArch64 GCC. Linux two-worker CPU affinity also exercised. |
| x86-64 host paths | Cross-compiled with GCC 13, FMA executable linked. Both vector widths present in object disassembly. No Turin execution. |
| SM 120 CUDA probes | Built, linked and inspected on Linux AArch64 with NVIDIA's CUDA 13.0 Update 2 components. Host binaries must be rebuilt on G4. No CUDA execution or sanitizer run. |
| fio | Bash syntax and refusal path checked. Mixed-job options parsed with fio 3.36. No device I/O benchmark. |
| Timing recorder | Exercised on local synthetic CPU success and error paths. No local timings presented as G4 results. |

Use the [open questions table](measurements/README.md#questions-still-requiring-a-guest) to distinguish testable guest properties from hidden physical details. For each new measurement keep the actual build, input, placement, resource state, verification result and raw data. Preserve contrary observations with their versions.
