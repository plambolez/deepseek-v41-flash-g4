# Cold starts on G4

These measurements come from earlier builds. Source revisions identify
the original experiments and may be absent from this single-commit snapshot.
Private resource names and IDs are omitted. In the JSON and CSV extracts,
`native-01`, `native-02`, `row-index`, `uniform-index` and per-shard labels
stand in for Cloud Storage generations. Use [your own pins](../../cloud/README.md#configure-your-project)
when reproducing a run. Byte counts, timings and content hashes are preserved.

The [storage cost analysis](storage.md) separates fixed loading, early
conversations and VM time. The [elastic Engram release](engram.md) measures the full pre-handoff
delivery curve, startup, native parity, memory and read costs. The
[previous DSpark release](dspark.md) includes the plain and mixed
decode controls. For the live API see [serving instructions](../README.md#serve-on-a-g4).

The [earlier 2016d production image](fmx1.md) reached a median
**59.77 seconds** from submission to visible text across three fresh
G4 Spot launches. The [row-aligned cold trials](row.md) cover the
subsequent memory fix, load times and recovery from Spot stockouts.
The earlier native measurements follow.

On 2026-12-20 the original production image returned the correct answer **475.6 s**
after submission on a fresh Spot G4. Including the first failed allocation
and manual zone change, the wall clock was **507.6 s**. The first visible
answer came in one SSE chunk. The client cannot resolve individual GPU
token times inside that chunk.

For the newer same-machine comparison, see [resident transfers](resident.md).
Those trials start the clock on a running VM. The [storage client and
Engram experiments](transport.md) isolate transfer, ordering and memory
costs without serving a prompt. The [shared downloader trials](download.md)
cover C4N verification cost and N4D socket, affinity, gVNIC and page-read
controls. See [streamed FMX1](fmx1.md) for the three-tier archive and fresh
zero-spill trials.

## Successful full cold starts

One launch per configuration. Each ran DeepSeek V4.1 Flash 1214 native
MXFP4, Basalt 0.10.0, one RTX PRO 6000 at a 600 W limit, driver 580.196.07,
one running request, FP8 KV, 131,072 maximum positions, no drafting or
thinking. All three answered `42` to `Reply with only the result of 17 + 25.`
The engine counted 16 prompt tokens, none cached, and two completion tokens.
This proves the cold serving path for a short request. It says little about
answer quality, steady decode speed, long prompts or distribution tails.

| Event or duration in seconds | [Local v1](2026-12-20/local.json) | [Dev v3](2026-12-20/dev.json) | [Prod v3](2026-12-20/prod.json) |
|---|---:|---:|---:|
| Iowa zone suffix | b | b | f |
| VM creation returned | 19.0 | 31.0 | 20.0 |
| First HTTP health response | 551.1 | 72.7 | 69.3 |
| Guest pack staging duration including flush | 493.8 | 389.2 | 419.1 |
| Integrated loader duration before backing-file wait | — | 87.8 | 178.1 |
| Integrated loader wait for backing files | — | 281.4 | 212.2 |
| Server prompt processing | 2.73 | 2.72 | 2.71 |
| **First visible answer from submission** | **650.5** | **456.3** | **475.6** |

VM creation, HTTP and first answer are elapsed client marks. The other
rows are durations on the guest and overlap. The baseline first staged
both parts, then loaded 214.9 GiB in 90.9 seconds. Both integrated runs
streamed 221,847,552,000 bytes (206.6 GiB) into resident expert destinations during
the initial load. Dense reads were local. Concurrently the staging workers
wrote the full 510,747,237,457 bytes to RAID 0 from the same regional bucket.
The large additional read is deliberate to maintain local backing for every
potentially evicted expert. The engine blocked until both files had flushed.

The dev trial queued the POST at 75.6 seconds during a registration race.
The health body still said `loaded=false`. The client submission clock includes
that wait. The corrected production controller required `loaded=true` before
sending the POST at 472.2 seconds. It took another 3.4 seconds to see the
answer. Comparing POST-to-answer alone would misrepresent cold start.

**Interpretation.** The two streamed runs show that weights can reach real
engine allocations while local files are still incomplete. Staging itself
varied by more than 100 seconds across the three trials. Different hosts,
zones, guest entry points and controller revisions make this an integration
test, not a controlled estimate of loader speedup. The same bytes took
twice as long to reach memory on the prod run as on dev. Neither the smaller
image nor the zone is established as the cause.

## Failures and operating choices

* [Automatic RAM placement](2026-12-20/automatic-ram-failure.json) initially
  chose 221 RAM experts per layer. Linux killed the engine after placement.
  The HTTP connection closed during a retry. The successful runs used
  `--resident-budget-gib 136`, keeping 101 GPU homes, 194 RAM homes and
  89 file homes per layer. That puts 3,560 experts (62.3 GiB) on disk.
  The cap is a working control, not a measured optimum.
* [Iowa capacity](2026-12-20/stockout.json) prevented the first production
  launch in b. The retry in f began 32.003 seconds after initial submission,
  including the failed API operation and manual intervention. No object
  copying between zones was necessary. The current controller
  [retries other Iowa zones](../README.md#run-a-cold-start) by default.
* The original paired runs used the v3 development and production images. The dev build used source bundle
  `86eaa8c754f36a7c2bc35ff5ea5149c68b94cf1034d7870cac0087daf0996fc2`.
  Production passed the inherited runtime manifest check after tooling
  removal. Its engine SHA-256 was
  `358f49a9032be6edd4d431372dbd5873659a897666cad980102a6adcc1439540`.
  GCE reported archive sizes of 6.51 GB and 2.21 GB respectively. The
  retained v2 pair predates the RAM fix. The original v1 image remains
  the local-loading baseline with the [injected guest scripts](../image/README.md).
* All test VMs, CPU builders and temporary disks were removed. The JSON
  files are reviewed extracts from the controller, guest and engine logs.
  Source revisions denote the local controller at launch. Baked content
  is identified separately by its digest.

## Progressive loading on an existing dev VM

A [single integration trial](2026-12-20/progressive.json) on a fresh Spot
G4 in us-central1-f returned **42** and then correctly counted from 1 to 16
while Engram was incomplete. A third request returned **52** after direct
local reads took over. The build used the v3 dev image with an incremental
SM120 rebuild of the changed sources and updated guest scripts. The JSON
records the base and overlay digests separately. The baked v3 images
alone still use the old loader.

The first controller used `--existing` during service startup, after VM
allocation and compilation. It saw the first answer at 229.565 seconds,
6.749 seconds after POST. This excludes provisioning and build time.
Use the earlier full cold starts only for their original measurements.

* Basalt streamed 221,847,552,000 resident expert bytes in 187.198 seconds.
  Guest placement through spill flush took 77.452 seconds for 66,930,278,400
  bytes. These operations overlapped. The loader logged 0.000 seconds of
  expert gate wait. The model directory occupied 269.06 GiB at the end.
* The follow-ups ran over guest loopback after the first request completed.
  The counting reply finished at guest uptime 330.821 seconds, 39.309 seconds
  before the Engram flush. Its 32 completion tokens arrived in 31 nonblank
  chunks with a maximum gap of 0.815 seconds. The server reported 2.5
  tokens/s for this reply. Static spill, background disk writes and remote
  fetches all warrant attention before drawing conclusions about speed.
* Across both early replies the reader requested 77 batches, with 991 pages
  from GCS and 2,537 local pages. The first uncached batch after the flush
  switched to direct reads. The expert file stayed sparse throughout.

This validates early serving on the native pack. Future quantizations need
their own residency, quality and latency checks. Long prompts could make
the per-page HTTP cost substantial.
