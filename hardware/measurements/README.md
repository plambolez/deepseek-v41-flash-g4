# How to establish a result on G4

No guest benchmarks are included. Keep the machine inventory and accepted guest measurements in [G4.md](../../G4.md). Store raw local traces separately. This chapter defines how to interpret them. [Probe commands and units](../probes/README.md) cover all synthetic tests.

## Start with a correctness control

Rebuild the intended binary on Linux x86-64. Record source hashes and compiler output. Check visible GPU name, CC, SM count, actual memory and partition from the same execution environment. Run `build/packer` then `build/mma`. For each new kernel test aligned and legal offset inputs, one-less/exact/one-more than each tile, minimal and ragged shapes, nonzero accumulator, cancellation, outliers, NaNs and infinities where representable. Separate reference rounding of stored inputs from arithmetic error. Poison unused padding, initialize output guards and verify the whole result. Check status and asynchronous failure. Run timing only after correctness checks pass.

```sh
compute-sanitizer --tool memcheck --error-exitcode 3 build/mma
compute-sanitizer --tool initcheck --error-exitcode 3 build/gpu gather 4096 2 1 4
compute-sanitizer --tool racecheck --error-exitcode 3 build/mma
compute-sanitizer --tool synccheck --error-exitcode 3 build/mma
```

These are CLI smoke examples. [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/) tools have different coverage. Memcheck catches many invalid and misaligned accesses. Initcheck targets uninitialized reads in supported spaces. Run racecheck on actual shared-memory pipelines and synccheck on actual barrier and warp operations. The MMA probe uses registers and no shared-memory handoff. No clean sanitizer run proves a global-memory publication protocol correct. Instrumentation perturbs timing.

## Trace the critical path before requesting counters

On a quiet allocated guest, collect a plain run first. Then use [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) for the host/device timeline. Use a fresh output directory to avoid overwriting reports.

```sh
trace=$(mktemp -d)
nsys profile --sample=none --trace=cuda,nvtx,osrt --stats=true \
    -o "$trace/duplex" build/gpu duplex 16777216 8 4
nsys profile --sample=none --trace=cuda,nvtx --cuda-graph-trace=graph \
    -o "$trace/graph" build/gpu graph 4 20 64
```

* Identify host preparation, API call, queue delay, first actual work, GPU operation, completion signal, thread wakeup and next useful CPU action. API return may precede or follow device start. Subtracting API duration from kernel time does not measure waiting.
* Mark iterations and record dependencies. For overlapping intervals A and B, busy union time is |A|+|B|−|A∩B|. A kernel overlapping a DMA can take longer. Measure total makespan and both isolated baselines. If isolated times are a,b and concurrent makespan c, `(a+b−c)/min(a,b)` is an effective overlap estimate. Values outside [0,1] may reflect contention, altered cache state, clock changes or interval errors. Inspect the trace.
* For CUDA Graphs start at graph granularity. Trace individual nodes only for a focused experiment. Compare the same run without tracing to quantify perturbation. Graph construction and first replay have different costs.
* With [CUPTI Activity](https://docs.nvidia.com/cupti/api/group__CUPTI__ACTIVITY__API.html) correlate runtime/driver records to kernels and memcpys by correlation ID and retain device, context, stream, thread and timestamps. Use external correlation IDs to attach task identity and NVTX for ranges. Keep callbacks short. Reuse buffers, drain them outside the critical path and check dropped-record counts. Missing records can fabricate idle gaps.
* Log [NVML](https://docs.nvidia.com/deploy/nvml-api/index.html) or [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html) clocks, power cap and draw, temperature, throttle reasons and PCIe speed over the run. Correlate timestamps. Sampling cannot resolve individual microsecond kernels. Record ECC mode and errors, guest CPU steal, faults, context switches, storage and unrelated device load. Record unavailable properties as unavailable. Do not silently substitute product peaks.

## Inspect one representative launch

[Supporting CLI options](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) and [counter semantics](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) vary by profiler and chip. Query before requesting a large set.

```sh
ncu --version
ncu --list-sections
ncu --query-metrics
ncu --kernel-name-base function -k gather --launch-skip 1 --launch-count 1 \
    --section LaunchStats --section Occupancy --section SpeedOfLight \
    --section MemoryWorkloadAnalysis build/gpu gather 268435456 3 1 8
```

Confirm the matched function and launch ordinal. The probe has one warmup. If matching or permissions fail, preserve the error. A VM may expose CUDA execution but restrict performance counters. Keep the uninstrumented comparisons. No driver security or VM isolation changes are needed. Never convert inaccessible counters to zeros.

| Question | Candidate metric or section to query | Follow-up |
|---|---|---|
| Did the kernel wait for eligible warps? | SchedulerStats, WarpStateStats, `smsp__warps_eligible.avg.per_cycle_active` | Compare achieved to theoretical occupancy, issue rate and [stall reasons](../gpu/execution.md). Sampled stall fractions are not additive time budgets. |
| Did addresses fragment? | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` and corresponding requests | Compare sectors/request against active lanes and bytes per lane for that instruction. Do not include unrelated stores or TMA in the denominator. |
| Did traffic hit L2? | MemoryWorkloadAnalysis, `lts__t_sectors_op_read.sum` and matching hit/miss classes | Separate source units and requests. L2 serves more than SM global loads. Compare L2 sector bytes with DRAM reads separately. |
| Did DRAM saturate? | `dram__bytes_read.sum`, `dram__bytes_write.sum`, elapsed time | Compare bytes/time with a measured matched read/write mix. Cache hits, compression, writeback and other clients can change the ratio to nominal bytes. |
| Did registers reduce useful work? | LaunchStats, Occupancy, SourceCounters, local traffic and SASS | Compare allocated registers, spills, block residency and dynamic local operations at fixed output. |
| Is the tensor pipe doing useful work? | InstructionStats and chip-specific tensor metrics, source/SASS | Count active output tiles, padding, shape, accumulation and epilogue separately. Inspect conversion and scale work. Instruction count alone cannot give useful FLOP/s. |

Keep units, scope and rollups attached. A per-SM average per active cycle differs from chip totals per elapsed cycle. Use `ncu --query-metrics-mode suffix --metrics dram__bytes_read` to inspect available rollups. A high throughput percentage in a composite section can identify one saturated constituent. It is not necessarily a percentage of every unit on the chip.

**Replay pitfalls.** Nsight Compute can serialize kernels, save/restore memory, flush caches and control clocks. Host and event times during replay include instrumentation. For a warm dependent sequence consider deterministic application replay with `--replay-mode application --cache-control none`. Reproduce the same precursor operations and launch order. This does not guarantee identical cache contents. A kernel waiting for host or peer progress can hang in kernel replay. Use timeline or range/application profiling appropriate to the dependency. Record clock-control mode, replay passes and cache controls. Measure speed independently.

## Quantify the bottleneck and uncertainty

1. Build one row per stage with useful work, instructions, logical bytes, distinct bytes, sectors, actual DRAM bytes, PCIe payload and guest device sectors. Mark measured, calculated or unavailable for every quantity. Never add nested byte counts as if they were separate user data.
2. Fit `T(B) = intercept + B/rate` within one regime. Plot residuals or inspect them by size. Split at saturation, cache or staging transitions. A negative intercept suggests an unsuitable interval. Recheck timer resolution, synchronization, first-use overhead and changing clocks.
3. For each resource compare total **service demand** over the same time interval with sustained capacity under that operation mix. The optimistic lower bound is the larger of the longest dependency chain and the largest per-resource demand/capacity time. Sum work sharing a bottleneck first. Add work separated by hard serial dependencies. Report separately the measured uncovered wait. A roofline requires a distinct arithmetic intensity at each boundary.
4. Randomize paired A/B order over independent rounds. Keep repetitions within one warm process separate from independent guest starts. Record all raw samples, including failures and tails. Report medians and paired differences with a confidence interval resampled over independent rounds when there are enough. Preserve autocorrelation with run-level or block resampling. Avoid treating consecutive inner-loop iterations as independent experiments.
5. For claims about tail latency, include request arrival and queue time. A benchmark issuing only after completion hides backlog during slow periods. Compare scheduled arrival traces at identical offered load. Reject an apparent improvement that changes numerical tolerances or useful work without saying so.

## Questions still requiring a guest

| Unknown | Minimum useful evidence | What it cannot settle |
|---|---|---|
| Enabled resources and free memory | `gpu info`, loaded modules and per-phase memory deltas | Physical disabled SM positions and scheduler mapping |
| CPU width and NUMA exposure | CPU flags, XCR0, pinned FMA and read/chase scaling by sibling and node | Physical channel entitlement and BIOS settings |
| Sustained GDDR rate and cache reach | Working-set, stride and chase curves plus DRAM/L2 counters if available | Exact hash, associativity or TLB geometry from one knee |
| DMA concurrency, host mapping and PCIe link | Under-load link report, both directions, duplex, pinned/pageable/mapped and a timeline | Physical switch topology from a virtual tree |
| Kernel startup and persistent memory | Fresh process, first and repeated launches, allocator and module deltas | Cause of a delta without a controlled module comparison |
| GDS eligibility and disk limits | Stack inventory, direct path confirmation, read-only fio with member counters | NAND organization behind Titanium |
| Actual instruction rate | Executed cubin, single-chain and saturated sweeps, clock and resource telemetry | Timing every other instruction with a similar mnemonic |
