# CUDA execution, allocation and synchronization

See [compiler experiments](compiler.md), [warp and block execution](../gpu/execution.md), [device-side asynchronous copies](../gpu/async.md), [host and peer paths](../interconnect/README.md) and [profiling](../measurements/README.md). These are API contracts and experiment designs. Scheduling behavior beyond a documented guarantee must be observed.

## Context and launch lifecycle

* [Runtime vs Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html). The runtime normally uses the device's per-process primary context, unless the calling thread has another current context. Use `cudaSetDevice` on each submitting thread. Driver users initialize with `cuInit`, retain the device primary context and manage per-thread current context with set or push/pop. Track ownership through library calls. `cudaDeviceReset` can invalidate other clients sharing a primary context. Check return codes immediately, kernel submission with `cudaGetLastError` and asynchronous failure at a known event or sync boundary. A success at submission alone is inconclusive.
* Separate library loading, runtime and context creation, module load/JIT, pool growth, algorithm selection and first use. Check `cuModuleGetLoadingMode` and the [lazy loading guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html). `cudaFuncGetAttributes` forces the relevant kernel to load. Record free memory at each stage. A preallocator that takes virtually everything before the first launch can prevent later module loading. Report baseline before preloading as well as steady state.
* Measure the enqueue cost on the host and the interval to **useful completion**. Record NVTX ranges around host preparation, submit, wait and consume. Concurrent work can increase GPU duration while lowering makespan. To expose driver bottlenecks compare one submitting thread feeding N streams with N threads feeding one stream each. Hold ordering, batch size, CPU placement, synchronization frequency and output constant.
* [Streams and events](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html). Submit independent work to explicit `cudaStreamNonBlocking` streams. Legacy stream 0 can impose cross-stream barriers on blocking streams. Per-thread defaults have different semantics. Audit library handles, translation-unit flags and calls without stream arguments. `cudaStreamNonBlocking` concerns ordering with the legacy stream. It makes no promise of instantaneous API return.
* Query `cudaDeviceGetStreamPriorityRange`. Smaller numeric values represent higher priorities. Priority is a scheduling hint for pending work, with no deadline, copy-engine arbitration or reliable preemption of a running grid. Compare long CTAs and smaller work units with the same total useful work. Report the wait of the short operation as well as slowdown of the long one.

## Pipeline with explicit ownership

For slot i use separate pinned host input/output, device input/output and three events created with `cudaEventDisableTiming`. This pseudocode omits error checks. Initially each slot is free. The following schedule reuses a complete slot after its output returns.

```cpp
if (slot.busy) {
    cudaEventSynchronize(slot.returned);
    consume(slot.host_out);
}
fill(slot.host_in);
cudaMemcpyAsync(slot.in, slot.host_in, bytes_in, cudaMemcpyHostToDevice, upload);
cudaEventRecord(slot.ready, upload);
cudaStreamWaitEvent(work, slot.ready, 0);
kernel<<<grid, block, dynamic_bytes, work>>>(slot.out, slot.in);
cudaEventRecord(slot.computed, work);
cudaStreamWaitEvent(download, slot.computed, 0);
cudaMemcpyAsync(slot.host_out, slot.out, bytes_out, cudaMemcpyDeviceToHost, download);
cudaEventRecord(slot.returned, download);
slot.busy = true;
```

Drain all busy slots and consume remaining outputs in logical order. CPU access to a slot needs normal host synchronization too. With distinct pools, host input becomes reusable after ready, device input after its last reader, device output after returned, host output only after consumption. Add edges for additional users. A wait observes the event recording current when the wait is enqueued. A never-recorded event can look complete. Prevent generation mixups on ring wrap, failures and cancellation. A host callback must not call CUDA. Keep blocking I/O off the callback path.

A first model for N independent uniform jobs with stages A,B,C on three dedicated resources is `A+B+C+(N−1)max(A,B,C)`. If both copies share one resource the steady lower bound includes A+C. Add shared DRAM and CPU demands. A ring of R slots with lifetime D cannot sustain more than R/D jobs per unit time. Sweep R from one to saturation and include allocation, fill and drain in the full measurement. Try stage-major and slot-major issue order. Use `cudaMemcpyBatchAsync` only for independent copies within a batch. Ordering between individual entries is unspecified. Check source-access order, descriptor semantics and lifetimes against the [matching API](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-runtime-api/group__CUDART__MEMORY.html). In 13.0.2 headers the runtime signature ends with attributes, attribute-start indices, number of attributes and stream. Recheck code ported from earlier toolkit versions.

### Reduce submission or synchronization work

| Technique | Required invariant and experiment |
|---|---|
| [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) | Capture records work. Fork side streams through captured events and rejoin them before ending capture on the origin. Avoid synchronizing captured streams or using prohibited implicit operations. Keep pointed-to buffers valid. Compare capture, instantiate, upload, first replay, parameter update and warm replay independently. |
| Graph update | Stable topology permits selected node parameter updates. Check update status and error node. Rebuild when incompatible. A single executable serializes its own executions. To test overlap use separate executable instances and storage. Host changes to ordinary variables do not mutate captured kernel argument values. |
| Fusion | A producer and consumer in one kernel can keep intermediates in registers/shared memory. Include larger live ranges, reduced parallelism, redundant boundary work and loss of global synchronization. Compare separate launches, graph replay and fusion over the same inputs. |
| [Programmatic dependent launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html) | On supported devices use the programmatic serialization attribute on the secondary and trigger completion in the primary. Do only independent secondary work before `cudaGridDependencySynchronize`. Never require overlap to make progress. Check whether enough resources remain for the secondary. |
| Persistent grid | Bound queue depth, use an explicit generation counter and publish completed outputs. A spinning consumer can occupy every resource needed by a producer. Use an independently progressing producer, exit protocol and bounded trials. Compare against conventional tiled launches for skew, empty-queue cost and fairness. |
| Cooperative launch | Query `cooperativeLaunch` and compute the grid limit from actual occupancy, dynamic shared memory and available SMs. Launch cooperatively for grid-wide barriers. A normal grid with a software spin barrier can deadlock. All participants must reach each collective. |

For a graph with one-time setup S and per-iteration update U compare `N × ordinary` against `S + N × (U + replay)` using the same clock boundary. A graph may eliminate idle gaps without changing a single kernel. A shorter host submit with unchanged GPU completion has a different benefit.

## Allocation, sharing and partitioning

[Stream-ordered allocation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html) returns a pointer immediately for an allocation ordered in a stream. Every use needs ordering after allocation and before freeing. For fan-out record an allocation-ready event, wait in each consumer, record per-consumer completion, join them in the freeing stream and enqueue `cudaFreeAsync`. Do not rely on `cudaFree` to synchronize allocations obtained asynchronously.

* Query `memoryPoolsSupported` and identify the actual pool. Log `cudaMemPoolAttrUsedMemCurrent`, `ReservedMemCurrent` and both high-water values. The difference includes reusable pool space. It does not report all driver, context or library allocations.
* The release threshold controls opportunities to return excess memory to the OS during synchronization. The default pool can shrink repeatedly. A high threshold can stabilize repeated alloc/free patterns at a footprint cost. Compare explicit trim at phase boundaries. It is not a hard allocation cap.
* Separate reuse along existing event dependencies, opportunistic reuse of completed frees and allocator-inserted internal dependencies. Under pressure an internal dependency can put an unrelated stream on the critical path. Compare timeline edges and peak reservation with `cudaMemPoolReuseAllowInternalDependencies` disabled in a test pool. Watch for failures when reuse is restricted.
* [Virtual memory management](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html) separates VA reservation, physical backing, mapping and permissions. Query `cuMemGetAllocationGranularity` with the actual location and handle properties. Round lengths and offsets safely. Reserve a large span, `cuMemCreate` a chunk, `cuMemMap`, then `cuMemSetAccess` for each accessor. A mapping holds a reference after `cuMemRelease`. Drain users before unmapping and finally free the VA reservation. Mapping costs can dominate fine-grained remaps. Stable addresses help graphs only while the intended mappings remain valid. Allocation granularity does not reveal hardware TLB page size.
* Across processes use documented [CUDA IPC](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html) handles or exportable VMM/pool handles. Importers may see different addresses. Exchange offsets, readiness and release acknowledgments. Export dedicated allocations rather than exposing unrelated suballocations. Importers close their mapping before exporters free. An IPC event needs interprocess and disable-timing flags. Avoid inheritance of initialized CUDA state through fork.
* Separate contexts can consume extra memory and introduce scheduling switches. [MPS](https://docs.nvidia.com/deploy/mps/latest/index.html) permits supported client work to share scheduling resources. Measure active-thread limits as provisioning controls. [Green contexts](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html) can provision SM groups and work queues with supported drivers. Query actual split sizes and cluster restrictions. Neither dedicated SMs nor queue hints promise dedicated DRAM bandwidth. [MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html) has distinct hardware partition profiles. Inspect existing configuration before interpreting resource counts. No partition changes are required by the probes.

When overlap disappears test lazy module loads, graph serialization, default stream ordering, implicit allocation work, memory pool reuse, saturated SM resources and shared copy paths separately. A concurrent-kernel capability bit establishes possibility only.
