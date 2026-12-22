# Moving tiles on SM 120

Here "async" refers to instructions issued by device threads. These mechanisms move data within a kernel. A stream's host-initiated DMA transfer has separate completion semantics.

## Choose a path before designing the pipeline

| Path | Data path and candidates | Work still owed |
|---|---|---|
| Plain loads and stores | Global → registers, optionally registers → shared. Good baseline for one consumer, indirect gathers, transform during load or tiny transfers. | Address generation, registers live until use, any shared-memory rendezvous. |
| LDGSTS (`cp.async`) | Each lane initiates a global → shared copy without carrying the payload in its general registers. Good for independent subtiles or irregular rows that coalesce within each warp. | Per-lane indexing, valid alignment, grouping and consumer synchronization. |
| TMA (`cp.async.bulk`, `cp.async.bulk.tensor`) | A designated thread can initiate a whole transfer. Linear bytes or a descriptor-driven multidimensional box, global ↔ shared. Useful for regular tiles or amortized descriptors. | Barrier state, byte counts, layout restrictions, proxy ordering, staging capacity. |
| Distributed shared memory (DSM) | Blocks in a cluster access each other's live shared storage. Useful when exchanging data is cheaper than duplicating computation or materializing an intermediate in global memory. | Co-residency, mapped address, remote latency, synchronization and lifetime. |

The [CUDA asynchronous copies chapter](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) has complete C++ variants including producer/consumer warp specialization. The [PTX ISA §9.7.10.28](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async) defines the operations. Inspect the emitted binary. Different overloads of `cuda::memcpy_async`, alignment proofs, type traits and target flags can yield different paths.

## Element copies and the ring-buffer invariant

*Specified.* For `cp.async.ca.shared.global` use 4, 8 or 16 bytes per issuing thread, each pointer aligned to that size. The `.cg` form takes 16 and requests global-level caching. A full warp copying consecutive 16-byte chunks moves 512 bytes, or 16 aligned sectors under ideal placement. Align the base of each warp tile to 128 B when possible. A `cuda::aligned_size_t<N>` argument promises alignment of both pointers and divisibility of the byte count. Check subview offsets, row pitches and tail lengths before making this promise. Prefer trivially copyable payloads.

For a partial tail, PTX's smaller source-size operand fills the unused destination bytes with zero. Its ignore-source predicate fills the entire destination with zero. Masking the whole instruction leaves old shared bytes behind. Keep pointer arithmetic valid even for lanes contributing padding and choose an appropriate identity when zero would change the result.

*Protocol for a uniform block where every thread produces and consumes.*

1. Issue copies into disjoint destinations for tile 0. Each thread executes `cp.async.commit_group`. Groups describe a thread's own copies. Overlapping writes inside a group have undefined behavior.
2. With two slots, issue and commit tile 1 before consuming 0. After two commits, `cp.async.wait_group 1` permits only the newest group to remain outstanding. Each producer waits, then the block executes `__syncthreads()` so other lanes can consume the finished slot.
3. Compute on tile 0. Execute another block barrier before **any** thread overwrites slot 0 with tile 2. Repeat this schedule with the slots reversed. For the last tile, or a one-tile input, wait with 0. Skip a zero-tile input uniformly.
4. `wait_group 0` covers committed copies. `wait_all` also commits outstanding ungrouped copies. Neither primitive generally orders unrelated memory. Keep commit and arrival converged. The [CUDA 12.8 pipeline discussion](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#warp-entanglement-commit) explains how divergent commits can expand the warp sequence and cause excessive waiting.

A dedicated producer warp requires a protocol such as separate full/empty barriers or a partitioned block-scope `cuda::pipeline`. A consumer waiting on its own empty group has learned nothing about a producer warp. The number of software slots is a separate quantity from the groups a compiler can encode, the number of copies per group, and the unknown physical request capacity. Check the target assembler and generated waits when increasing depth.

## TMA contracts

The [CUDA alignment tables 24 and 26](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) and [driver tensor map API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html) give these starting points.

- For ordinary 1-D bulk copies, align both addresses to 16 B and transfer a multiple of 16 B. Align the shared barrier to 8 B.
- For an ordinary tiled tensor map, use a 16 B aligned global base, higher-dimension byte strides divisible by 16, 128 B aligned shared buffer and transfer a multiple of 16 B. Check the exact encoding for packed formats, interleave and swizzle. `cuTensorMapEncodeTiled` takes global extents in elements, strides in bytes (fastest stride implicit), box extents and element strides. Keep the 1–5 dimensions in fastest-first order. Check the returned status before launch.
- A row-major 37-column FP32 array with logical rows of 148 bytes can use a 160 B pitch. Describe 37 logical elements along dimension 0. A contiguous 32 × 8 tile occupies 1,024 B. For boundary tiles use the descriptor's defined fill behavior or a separate edge path. Verify padding, all corners and guards with a coordinate-encoded pattern.
- For a reused immutable descriptor, pass `const __grid_constant__ CUtensorMap` by value per the CUDA example. Updating a map in device memory introduces a separate tensor-map proxy visibility obligation. Use the documented release/copy and matching acquire fence at the needed scope and keep old descriptors alive through outstanding uses.
- A 128 B swizzle permutes 16 B chunks. Start with a 128 B aligned global allocation, a 128 B inner tile span and 1,024 B aligned shared base to align the repeating pattern. In the guide's 8 × 8 `int4` example, chunk column `c` in row `r` becomes `c ^ r` at that base. A shifted buffer needs the documented offset. Include all stage alignment gaps in the allocation and adjust **every** consumer's indexing.

**Load into shared.** Initialize a block-scope transaction barrier for the intended arrival count. Publish initialization to the async proxy with `fence.proxy.async.shared::cta` and synchronize participants before use. One issuer launches the transfer and accounts for expected bytes before its final arrival. At the raw PTX level count expected transaction bytes once, in addition to participating arrivals. The barrier-aware `cuda::memcpy_async` can account automatically. Adding them again hangs the phase. Consumers wait for the corresponding phase to complete before reading. Protect the slot from refill until consumers release it. Do not lose phase parity when a ring wraps.

**Store from shared.** Each producer orders its writes into the async proxy via `cuda::ptx::fence_proxy_async(cuda::ptx::space_shared)`. Synchronize producers and issuer, then one thread launches the shared → global copy and commits a **bulk** group. A bulk `.read` wait permits reuse of source bytes once all those reads are finished. A full completion wait is needed for destination completion. Coordinate other lanes before reuse and establish the required synchronization with downstream readers. Ordinary `cp.async.wait_group` is a different mechanism.

## A production failure mode with a minimal reproducer

[CCCL issue 6708](https://github.com/NVIDIA/cccl/issues/6708) reports 4,532 MiB process usage on a Server Edition for a six-integer Thrust transform with tiny visible allocations. The [maintainer investigation](https://github.com/NVIDIA/cccl/issues/6708#issuecomment-3757402639) identifies auxiliary driver allocation when loading a kernel with a cluster-space destination on SM 120. [Commit 5c41a28, CUB bulk copy paths](https://github.com/NVIDIA/cccl/commit/5c41a285ec0b4f48cc2db246714ac40b8ad09d81) selects local shared destination when PTX ISA ≥ 8.6. [Updated reproduction](https://github.com/NVIDIA/cccl/issues/6708#issuecomment-3863401846) reports resolution with CCCL 3.2.0 for that case.

For local copies, compare explicit CTA and cluster destinations in **separate processes and modules**. Record free device memory after context creation, module load, first launch and warm repeats. Check actual CCCL headers, driver, runtime, lazy loading, PTX target and compiled code. An allocation delta at module load can survive a tiny launch. Avoid extrapolating the observed cost to all TMA operations or all drivers.

## Cluster experiments

[CUDA clusters and DSM](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#distributed-shared-memory) and the [Blackwell guide §1.4.1.2](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) specify co-scheduling inside a GPC and a portable ceiling of eight blocks, subject to device limits. Query cluster launch support, `cudaOccupancyMaxPotentialClusterSize` and `cudaOccupancyMaxActiveClusters` with the actual configuration. Grid dimensions count blocks and must be multiples of the corresponding cluster dimensions. Each block allocates its own shared memory.

Initialize local storage, call `cluster.sync()`, then use `cluster.map_shared_rank(local_ptr, rank)` to exchange data. Synchronize again before an owner exits or repurposes storage. Compare local, peer and global partial reductions for cluster sizes 1, 2, 4 and 8 where supported. Sweep aligned contiguous remote addresses, scattered accesses and atomic collision rates independently. Compare one shared producer with duplicate local loads served by L2. Report total runtime, residency, memory overhead and tail underfill. PTX §9.7.10.28 on bulk multicast names preferred targets that exclude SM 120. Measure multicast separately from ordinary DSM.

**Stage-depth experiment.** Hold useful work and grid fixed. Compare ordinary loads, LDGSTS and TMA with one to four slots of 24 KiB. At 2, 3 and 4 slots payload alone consumes 48, 72 and 96 KiB per block. Add descriptors, barriers, padding and other arrays. Query actual occupancy. Multiple stages only buy overlap if future addresses are known and the consumer has work between issue and wait. Record fill, steady state and drain separately, plus short grids where startup dominates. Check output with odd tails and synchronization sanitizers before recording time.
