# Resident expert loading on one G4

[Measurements](2026-12-20/resident.json) · [Reproduction and diagnosis](../loader/diagnosis.md)

These are fresh service starts on one running Spot G4 in us-central1-f
with the same SM120 engine. Each start used fresh files and a new home.
A guest loopback client checked the first visible answer to the same
16-token greedy arithmetic prompt, with zero prefix reuse. The clock
excludes Spot allocation, boot, RAID setup and compilation. See the
[earlier cold starts](README.md) for what those clocks cover.

## Why the same bytes can take twice as long

The historical 87.803, 178.073 and 187.198 second loads each transferred
221,847,552,000 expert bytes. Their first 17.89 GiB of buffered staging
already varied with them, at 8.87, 17.87 and 18.32 seconds respectively.
This step ran **before** the engine and expert socket started. It shares
the VM, HTTP client, storage service and network with the subsequent load.
The two slower runs used a production and a development image. There are
no historical request timings to pin that variation on a particular
backend, zone, cache or host.

We reproduced large variation on the **same VM**, even at fixed settings.
Between the two 32-worker controls, initial staging fell from 16.62 to
8.49 seconds and resident loading from 127.10 to 92.22 seconds. The
instrumented reader explains where the second difference arose.

| Per range or load | First control | Last control |
|---|---:|---:|
| Mean time to HTTP headers | 73.43 ms | 50.88 ms |
| Mean response body time | 47.37 ms | 35.55 ms |
| Mean local socket send | 1.61 ms | 1.77 ms |
| Mean engine range call | 122.53 ms | 88.32 ms |
| Average simultaneous calls | 30.66 | 30.46 |
| Longest engine range call | 5.17 s | 6.52 s |
| Sum of waits to reuse CUDA staging buffers | 0.144 s | 0.131 s |

With 31,801 requests and about 31 active calls, a 34 ms reduction per
request accounts for roughly 35 seconds. Most came before the headers
arrived. The two controls had zero retries. Even the faster control had a
six-second outlier. Check how often requests are slow and whether they
land near the end before optimizing for the single worst case.

The separate shared-queue probe reproduced this effect without CUDA or
the Unix socket. On a 24 GiB slice starting 32 GiB into the expert section,
the original reader went from 1.69 to 2.65 GiB/s across two controls.
On a different slice with concurrent buffered writes it went from
1.75 to 2.76 GiB/s. Those slices differ, so this cannot quantify the cost
of the background writes. Repeated reads and time are confounded. Always
repeat a control after a candidate.

## What changed

The guest gives Basalt and the sidecar a common concurrency budget. Each
sidecar thread reuses its own HTTPS session. The response reader validates
the range before consuming the body and can read a whole bounded range
at once. Plain CPU destinations can receive the socket data directly even
when unaligned. File reads keep their alignment requirements. Expert
offsets and lengths still come from the final engine plan.

## Full-engine trials

All trials returned `42`, with the same 101 GPU, 194 RAM and 89 file
homes per layer. Resident bytes totaled 206.612 GiB. The loader used
31,801 ranges and pinned staging in each trial. The controls reproduce
the earlier resident settings on this instrumented build. All runs used
the same updated background reader.

| Order | Workers | Body assembly | Resident s | GiB/s | Spill wait s | First answer s | Sidecar CPU s |
|---|---:|---|---:|---:|---:|---:|---:|
| A1 | 32 | Requests | 127.10 | 1.63 | 0.00 | 166.84 | 401.8 |
| B1 | 96 | Up to 8 MiB | 36.82 | 5.61 | 26.32 | 98.46 | 329.7 |
| C1 | 128 | Up to 8 MiB | 26.92 | 7.67 | 36.34 | 97.34 | 375.1 |
| B2 | 96 | Up to 8 MiB | 33.34 | 6.20 | 29.83 | 96.53 | 343.2 |
| A2 | 32 | Requests | 92.22 | 2.24 | 0.00 | 124.92 | 443.2 |
| D1 | 96 | Requests | 32.67 | 6.32 | 31.63 | 95.07 | 530.5 |
| E1 | 64 | Up to 8 MiB | 44.42 | 4.65 | 18.32 | 93.83 | 315.2 |
| C2 | 128 | Up to 8 MiB | 24.92 | 8.29 | 38.24 | 97.09 | 384.8 |

A1 through A2 bracket the 96 and 128 worker settings with controls.
D1 kept the original response assembly at 96 workers. E1 tested a
smaller request budget and C2 repeated the high end. These are single
host observations after upstream probes. Do not treat them as independent
cold starts, combine their phases across trials or infer precision from
the small differences in answer times.

**Concurrency accounted for most of the gain.** At 96 workers, even
Requests' default body assembly took only 32.67 seconds for the resident
pass. It consumed 530 sidecar CPU-seconds. Reading up to a full range
at once took 330–343 CPU-seconds in the two 96-worker runs. The latter
saves CPU work. This sample does not establish a separate wall-time gain
from changing the body read size.

**Use 96 workers as a starting point.** The 64-worker trial already
finished before the spill but had less margin. For intuition, at 57.9
active calls and 31,801 ranges, a 63-second spill hides about 115 ms
per request. At 83 active calls it hides about 164 ms. The slower control
averaged 123 ms. These are estimates at fixed concurrency and byte counts.

Going from 96 to 128 in this Python experiment required eight additional
sidecar processes and about 512 MiB more engine staging space, plus any
conversion buffers. The [native sidecar](download.md#real-socket-path-on-the-matched-cpu)
has a different worker and buffer budget.
The native pack still waits on the 62.33 GiB spill, so a faster resident
pass alone does little for first text once it finishes ahead of that
flush. Retest the high end when a candidate fits entirely in memory.
Recheck actual allocation, mean request size, concurrency, generation
quality and pauses during background Engram loading.

## Memory for the next placement experiment

At 96 workers with large reads, the minimum sampled Linux MemAvailable
was 25.66 and 26.27 GiB through readiness. Basalt reported 3,385 MiB of
VRAM free after loading, 87,826 MiB free when the expert tier opened,
a 5.8 GiB host floor, and 23 expert CPU workers. See each trial's
`minimum_available_kib`, `vram_free_loaded_mib` and `ram_free_at_plan_gib`
in the [data](2026-12-20/resident.json). The engine releases the loader's
[staging buffers](../../basalt/src/core/loader.cpp) after loading.

MemAvailable includes reclaimable pages. Sampling can miss transient
peaks and stops before prefill. Peak locked and anonymous memory were
not recorded. A new quant that barely fits this arithmetic needs a live
allocation check with real prompt workspace, concurrent loading, CUDA
registration and the runtime reserve included.

## Trial notes

* The first upstream screen used fixed work per thread. It showed large
  variance but was sensitive to one slow thread. The recorded shared-queue
  trials match the engine's work distribution more closely. The last case
  of the first series at offset 160 GiB could not create a scratch file
  during host setup. The repeat used the serving account. Exclude the
  interrupted series from comparisons.
* C1 logged broken pipes from background pool workers after the answer,
  when the harness stopped their parent. The subsequent harness stops
  the group together. This changed teardown only. Health, output and
  resident byte checks ran before teardown.
* A visible arithmetic answer verifies the startup path on the current
  fixture. This test does not establish general model quality, sustained
  decode speed, long-prompt behavior or results for a different quant.
