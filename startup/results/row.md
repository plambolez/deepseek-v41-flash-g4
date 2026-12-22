# Cold starts with the row archive

21 December 2026 · [Measurements](row-startup.csv) · [Run instructions](../README.md#stream-the-certified-fmx1-archive) · [Warm decode](../../quant/fast/kernels.md)

On two fresh G4s in us-central1-b, starting downloads as RAM became
available cut **5.27 seconds from guest loading**. The first visible
answer arrived **6.81 seconds earlier**. The remaining difference came
from provisioning, client timing and the first request. These are single
launches. A stockout pushed the other launch of the same build to 105 s.

| Trial in order | Iowa zone | Expert load, s | Guest load, s | First visible, s | Min available RAM, GiB |
|---|---|---:|---:|---:|---:|
| Serial | b | 25.41 | 51.36 | 93.69 | 7.69 |
| Overlap | b | 21.38 | 26.62 | 67.68 | 7.57 |
| Batched, automatic retry | b → c | 28.33 | 33.44 | 105.01 | 7.17 |
| Batched, same zone as control | b | 16.36 | 21.35 | 60.87 | 7.08 |

All four boots returned `42`, counted from 1 through 12 while Engram
filled and returned `items[::-1]` after the switch to local reads.
Each guest recorded zero OOM kills and zero native expert bytes on disk.
The final same-zone run reached direct Engram reads 154.48 s after
guest loading began. The first request did not wait for that handoff.

The [first row attempt](../../quant/fast/wave3.md#cold-start) lost the
engine to the Linux OOM killer. The guest now keeps dense writes bounded
while CUDA registers expert RAM. The [supervisor](../loader/fmx_guest.py)
finishes the writes before allowing local tensor reads.

## What changed

* **Serial trial.** Finishing all dense writeback before engine launch
  avoided the crash but put 20.57 s of downloading and flushing on the
  critical path. This version was discarded.
* **Overlap.** Each dense worker completes its write before reusing its
  8 MiB slot. Engine startup overlaps these writes. Peak dirty pages fell
  from 10.60 GiB to 147 MiB and the last flush took under 1 ms.
* **Batched registration.** Downloads can start as soon as the driver
  has registered their destination. The earlier loader waited for both
  host partitions. The [new plan](../../basalt/src/fmx/fmx_read.hpp)
  keeps the same experts in the registered prefix, moves oversized
  packets to the end of each registered tier and cuts only at page-aligned
  boundaries between whole slots. It preserves 144 GiB of registration
  budget, 176 host workers and 88 GPU receive slots.

On the same running G4, reloading the experts with the new plan took
14.33 s against 21.15 s before. Both runs started with the other weights
and Engram already staged. Registration itself went from 7.66 to 9.90 s
but overlapped the transfers. A prototype cutting at fixed offsets took
13.32 s and failed the first prefill with a CUDA invalid argument.
The whole-slot version matched native replay in both decode modes.

## Spot availability

The controller's first request for the batched build in Iowa b received
`ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS`. After checking for a residual
VM and disk, the controller succeeded in c. The original clock includes
25.80 s before the second attempt. The rest took 79.21 s. Both host and
GPU transfers were longer on this guest. The log shows 27 expert retries
and 8.49 s of registration. It cannot isolate a cause for the slower reads.

During development a custom guest name also failed the old scratch
allowlist before any disk operation. A fresh purpose-named guest using
the new guard mounted all four blank disks and served successfully.
Three manual Spot attempts in b, c and f had failed for lack of capacity
before the first development guest became available in b.

## Method

Each timed launch used one new `g4-standard-48` Spot VM, a temporary
development image based on the 2016d build, fresh scratch,
the [1214 row index](../../quant/fast/wave3.md#archive) and the same
16-token arithmetic request as the [2016d production trials](fmx1.md#final-production-runs).
The old production median of 59.77 s used a different archive and engine.
The controller used Python 3.9.6 and Google Cloud SDK 596.0.1. Basalt 0.10.0
ran on a 600 W RTX PRO 6000 Blackwell Server Edition with driver 580.196.07,
CUDA 13.0, FP8 KV, one 131,072-token slot, dynamic vision, no drafting,
greedy sampling, thinking off and no tracing. Both the serial and overlap
trials used the kernel build at `08c09e3`. The batched build uses the
engine at `8b511f0` and guest at `dbdf737`. The CSV includes binary and
source bundle SHA-256 values.

The client clock starts before provisioning and stops on nonblank
answer text. Guest load starts at `fmx_start` and ends at local readiness.
The server launch, dense flush, expert stream start and direct Engram
marks use that same guest origin. Expert load measures FMX1 planning
through both transfers. These intervals overlap. Linux memory samples
run every 100 ms through direct handoff. Dirty and writeback maxima
can occur at different times.
