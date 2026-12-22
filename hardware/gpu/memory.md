# Follow a warp through the memory hierarchy

## Account at each boundary

For each **dynamic warp instruction**, form the set of byte intervals accessed by active lanes. Count distinct aligned 32-byte sectors intersecting their union. For a lane touching bytes A through B inclusive, those sector numbers span floor(A/32) through floor(B/32). Count 128-byte lines separately. The [Nsight Compute glossary and memory tables](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) model four sectors per L1/L2 line, with sector validity. An L2 request addresses sectors within one line. A warp instruction can generate several internal wavefronts and multiple requests downstream.

Calculated examples for a full warp reading one float per lane, base aligned to 128 B, lane i from 0 to 31.

| Element index | Distinct bytes | Sectors | Lines | Distinct bytes / sector bytes |
|---|---:|---:|---:|---:|
| i | 128 | 4 | 1 | 100% |
| i + 1 | 128 | 5 | 2 | 80% |
| i + 8 | 128 | 4 | 2 | 100% |
| 2i | 128 | 8 | 2 | 50% |
| 8i | 128 | 32 | 8 | 12.5% |
| 32i | 128 | 32 | 32 | 12.5% |
| 0 | 4 | 1 | 1 | 12.5% |

The last row supplies the same value to 32 consumers. Its low fraction can coexist with excellent performance. Conversely, two patterns with 32 sectors can differ in tag work and locality. A neighboring warp may reuse the fifth sector in row two. Neither sector count nor logical requests establish DRAM bytes. Compare global instruction counts, L1TEX sectors, L2 requests and misses, DRAM read/write bytes and elapsed time. Separate local, atomic and async traffic where available.

**Vectorization.** For four adjacent floats per lane, one aligned `float4` load ideally touches 16 sectors across the warp. Four scalar loads with stride 4 each touch 16 sectors per instruction. Even if all subsequent loads hit, issuing them costs work. If only one field is useful, a structure of arrays can reduce the useful stream to four sectors. Use correctly aligned typed storage with valid object lifetimes, handle tails explicitly and check the cubin. [CUDA global memory rules](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#device-memory-accesses) warn of incorrect results for unaligned wide accesses. A sufficiently aligned allocation does not imply aligned slices.

## Which storage serves the consumer?

- **Registers** hold thread-private live values. Dynamic indexing of a private array can force local memory even without allocator spills. Inspect local stack bytes as well as spill stores/loads. Local addresses live in device memory and can hit caches. Same relative word per lane favors coalescing. Try a statically indexed unroll, then compare register pressure, occupancy and local traffic.
- **Constant** storage has a 64 KiB logical space and an 8 KiB per-SM cache working set in [CUDA table 34](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html). Distinct addresses in a warp request serialize. Sweep 1, 2, 4, 8, 16, 32 unique indices with the table warm. For divergent indices compare ordinary cached global reads.
- **Unified L1/texture/shared** has 128 KiB per SM, shared up to 100 KiB. Increasing shared allocation can trade away automatic caching. Sweep dynamic shared reservation independently of useful work and mark every residency change. For spatially coherent 2-D reads compare texture and linear access with the same addressing and filtering semantics. Avoid texture reads of locations concurrently modified through other paths.
- **L2** is shared across SMs. The [reported full-board capacity](README.md) is a starting point for sweeps. Block traversal can alter reuse distance across the grid. Compare linear versus grouped traversal over the same tiles, with identical arithmetic and traffic inside each block. Block numbering supplies no execution-order guarantee.
- **GDDR7** sees residual traffic after on-chip effects. Vary pitches by a few sectors, allocation placement and independent streams. Repeat across allocations before attributing periodic troughs to memory partitions. The bus width alone gives no address hash or queue depth.

### Shared banks

The [Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks) describes 32 banks assigned to successive 32-bit words. For scalar 32-bit accesses bank = floor(byte_address/4) mod 32. For 32 active lanes accessing distinct words separated by stride s, conflict degree is gcd(s, 32). A column in a row-major `float[32][32]` hits one bank at 32 distinct words. Pitch 33 visits each bank once, at 128 B extra per tile. A shared read of one word can broadcast. Concurrent plain writes to one location are unsafe.

For wider accesses, examine the individual hardware wavefronts. Multiple ideal wavefronts for a large request are expected. Look for excess over ideal before padding. A 132-byte pitch can disrupt 16-byte row alignment, so the scalar fix may break a vectorized loader. Compare a [swizzled tile](async.md), transpose or different lane mapping with the actual consumer instructions.

### Cache hints and persistence

[PTX cache operators](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators) express performance preferences. Compare default loads, `.cg` (global-level caching) and `.cs` (streaming eviction preference) when a single-pass stream displaces reused data. A cache hint supplies no memory synchronization. Verify generated instructions because the target may implement variants identically.

For a repeatedly reused region competing with a larger stream, query `persistingL2CacheMaxSize` and `accessPolicyMaxWindowSize`. Follow [CUDA L2 access policy](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#device-memory-l2-access-management) to request a set-aside via `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)`, read back the actual limit, then set a stream or graph-node access window. `hitRatio` classifies a fraction of accesses for preferential treatment. It predicts no hit rate. Budget the sum of window bytes times requested fractions across active streams as a heuristic. Sweep zero policy, fractional and full preference. Disable windows and reset persisting state between trials after outstanding work completes. MIG disables the set-aside and MPS controls its size at server startup.

### Atomics and synchronization

[CUDA atomic semantics](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#atomic-functions) distinguish atomicity, scope and ordering. An ordinary relaxed counter increment does not publish surrounding payload. Use release/acquire at a scope including all participants for publication. Avoid relying on scheduling of unscheduled blocks for forward progress. Vector float atomic adds give elementwise guarantees. A coherent multiword record needs a distinct protocol.

Sweep uniform, skewed and unique destinations. Compare per-lane global updates, warp aggregation of matching keys and block-private shared accumulation followed by a merge. Include initialization, reduction and final writeback. Measure the effect of consuming versus discarding each atomic's old value. Preserve returned indices when aggregating reservations, and validate floating-point order sensitivity.

## Disentangle latency, bandwidth and translation

1. Build a single randomized cycle over a varying number of aligned nodes. One dependent pointer chain per active lane, with a final validated result, limits overlap. Sweep from KiB through several times L2, plot cycles per dependent step, repeat with L1-bypassing hints. Warm and cold passes answer different questions. Account for node spacing and sectors touched separately.
2. Keep the node count fixed while spreading nodes across more pages. Randomize intra-page offsets to avoid a fixed cache-set pattern. Repeat at several strides and allocations. CUDA virtual allocation granularity alone cannot identify physical page size. A latency knee is a translation hypothesis until cache and placement effects have been isolated.
3. Sweep independent chains, then active warps and blocks. For streaming tests use a large allocation, rotate buffers and validate results. At an illustrative 1 TB/s and 300 ns average residence time, Little's law implies 300,000 B in flight, about 9,375 sectors chipwide. This is a demand estimate, separate from hardware queue entries or warp count.
4. Repeat while an unrelated copy or compute kernel runs. Separate cache displacement, DRAM contention, lost residency and thermal changes by recording clocks, launch overlap, sector traffic and throughput of **both** operations. If counters are unavailable, preserve timing curves and label attribution unresolved.
