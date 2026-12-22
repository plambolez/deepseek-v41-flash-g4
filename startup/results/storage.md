# What would halve cold-start cost?

21 December 2026 · [Launcher and budget](../README.md#storage-cost-per-launch) · [Early workload](engram.md#storage-and-request-costs)

Count initial load requests separately from work done for early conversations.
Also choose an endpoint. The GPU serves while Engram fills, so the cost through
local handoff includes useful generation and can exceed the cost of a short
session that stops sooner.

## Metered G4 check

Release `cf73841` used the [early verification fixtures](engram.md#model-startup-and-native-replay)
with `--verify-engram --optional-gets 512`. The deliberately small cap
tested exhaustion. The normal allowance is 20,000. One Iowa b stockout
preceded a successful launch in c. The storage and VM availability checks
together took 1.63 s. The first visible answer was **42** after 87.90 s
from submission, 60.33 s from the successful create request. Guest model
load took 21.23 s and Engram became local 164.67 s from guest model start.

| Through handoff | GET attempts |
|---|---:|
| Bucket, pack and index metadata, including headers | 7 |
| Dense weights, drafter and other staged ranges | 2,293 |
| Expert packets, including one retry | 15,361 |
| Engram bulk | 12,087 |
| Required remote rows | 22,537 |
| Cache, including metadata and index | 166 |
| Predictions | 101 |
| Duplicates for slow reads | 245 |
| **Total** | **52,797** |

The three optional categories used exactly 512 calls. The scheduler
submitted 128 predictions and 246 duplicates. Counting queued work would
have overstated the number sent. Required reads continued after exhaustion.

Including two lists, the estimated startup charge was **2.113¢**.
The [1221g comparison](engram.md#storage-and-request-costs) estimated
2.84¢ from logical reads. The four early replies averaged **11.62 tokens/s**
here and 19.25 on 1221g. After handoff this run reached **105.35 tokens/s**.
These are different VMs with different timing and accounting. Treat the
roughly 26% difference in request cost as an observation. It does not
establish a causal speed or cost effect from lowering the cap.

Native replay added 12,627 GETs (0.505¢). All 12 answers and finish
reasons matched, including the returned top-five probabilities at all
1,576 positions. The engine reported one retry in the main load and
zero in replay. Both agree with the launcher report. No OOM kills.

The G4 used the 1221m development image. Its production derivative passed
the runtime hash comparison after removal of build tools. It did not
have a separate G4 launch. The [row index](../../quant/fast/wave3.md#archive) is unchanged.
Source bundle SHA-256
`af646d594868914e83e03665612aa6d902d83b2175f02f7c0f57831ef74caa95`.
Basalt 0.10.0 SHA-256
`a201bbf1ec520d120de873baaec4d852c075ccd2f59d0ad05b648b1a77b4fb0e`.
The RTX PRO 6000 ran at 600 W with driver 580.196.07.

## Can larger reads halve the request bill?

Yes for the fixed load, by estimate. The current [row archive](../../quant/fast/wave3.md#archive)
has 80 expert shards. Pairing adjacent packets **within each shard** would
require 7,680–7,720 GETs, including odd tails. Raising the background
Engram range from 16 to 48 MiB would require about 4,030 GETs, including
the buffered tail. Keep dense writes and the drafter at 8 MiB.

| Initial read plan | GETs before retries | [Standard Class B](https://cloud.google.com/storage/pricing#operations-pricing) |
|---|---:|---:|
| Current bulk and metadata | 29,746 | 1.190¢ |
| Paired experts and larger Engram ranges, estimate | 14,009–14,049 | 0.560–0.562¢ |

This saves about **53% of fixed GET charges**. It saves only **22%** on the
[70,968-request workload](engram.md#storage-and-request-costs) if all other
traffic stays constant. The table excludes the controller's bucket check
and two lists, about 0.001¢ per launch. No change to the read plan has shipped.

The timing risk is concentrated in expert delivery. Adjacent packets can
have different physical destinations and registration dependencies.
The reader would need to scatter them safely and keep GPU staging bounded.
The [G4 transfer trials](transport.md#why-stop-increasing-requests) found
long tails on larger reads. The Engram change would cut the writer from
24 to 10 workers within its 512 MiB budget. It adds no readiness gate,
but slower fill can prolong foreground misses. There is no measured
first-answer delta for this plan. At the [sampled Spot rate](../../budget.py),
**12 extra billable seconds erase the entire saving**. Keep the existing
plan unless a paired timing trial justifies the extra complexity.

## Can it halve the full bill?

For an illustrative 180 billable seconds, the [G4 Spot VM](https://cloud.google.com/spot-vms/pricing?hl=en)
and four local SSDs at $1.8828/hour cost 9.41¢. Add 1.19¢ for fixed
requests, giving **10.60¢**, or 12.25¢ with the 1221g early workload.
This excludes boot disk, retained objects, images, discounts and
verification. Use actual running seconds, subject to the
[one-minute minimum](https://docs.cloud.google.com/docs/compute-area/vcpus).
Provisioning and stockout wait affect the user's clock separately.

The [G4 write ceiling](https://docs.cloud.google.com/compute/docs/disks/local-ssd)
of 1,320 MiB/s puts the 202,758,032,400-byte table alone at about 146 s.
That costs 7.66¢ of running time, already more than half of 10.60¢.
Changing GET sizes cannot halve that bill.

For a short session, closing the VM when the work finishes already avoids
waiting for the table. For repeated starts, one alternative is to keep
only Engram on a prefilled zonal Hyperdisk. At 60 billable seconds and
17,659 remaining fixed GETs, a launch would be about 3.84¢ **if** it
could actually end then. A 190 GiB disk adds about
[$15.20/month](https://cloud.google.com/compute/disks-image-pricing)
before extra IOPS. Even in that optimistic scenario it takes about 225
starts/month to break even and about 1,043 to halve the combined cost.
A disk per fallback zone multiplies the fixed cost. The
[baseline 3,000 IOPS](https://docs.cloud.google.com/compute/docs/disks/hd-types/hyperdisk-balanced)
could also slow decode. For a session staying up for the same length of
time, there is no VM saving at all. Keep the current ephemeral design.
