# Zero-spill FMX1 startup on G4

**59.77 s median from submission to visible text** on three consecutive
fresh G4 Spot VMs in us-central1-b, 20 December 2026. All returned `42`.
First visible times were within 0.65 s of a minute, spanning 1.05 s.
Median guest load was **19.82 s**. Each run streamed 257,274,332,416
compressed expert bytes into permanent homes, with **zero expert SSD
payload bytes**. The guest verified the native expert hole before serving
and after Engram filled. This is a short, uncached arithmetic fixture in
one zone. Three launches do not establish a tail latency guarantee or a
launch success rate across zones.

## Final production runs

The historical runs used [the cold controller](../README.md#stream-the-certified-fmx1-archive)
with the 2016d production image and no `--verify-fmx` for
the first-request timing. The [matched dev and production pair](#parallel-launcher)
uses the same binary as the [verified overlap build](#overlapping-the-transfers).
The controller used Python 3.9.6 and Google Cloud SDK 596.0.1.
It issued the same 16-token greedy prompt with zero cached
positions, no route tracing and no first-request probability reporting.
All three streams had one nonblank answer chunk and two generated positions.
All three allocation attempts succeeded. The shared reader retried 4, 3 and
1 expert requests respectively. Each retry remained inside the measured load.

| Seconds | Launch 1 | Launch 2 | Launch 3 | Median |
|---|---:|---:|---:|---:|
| GCE creation call | 17.65 | 17.28 | 18.64 | 17.65 |
| Submission through model-load start, approximate | 37.92 | 36.61 | 35.83 | 36.61 |
| Guest load through local readiness | 18.52 | 20.40 | 19.82 | 19.82 |
| Within guest load, engine launch through readiness | 17.95 | 20.12 | 19.29 | 19.29 |
| Last required GPU copy from FMX1 planning | 13.53 | 14.84 | 15.25 | 14.84 |
| Both expert pools joined from FMX1 planning | 13.62 | 14.94 | 15.34 | 14.94 |
| SSH from submission | 57.49 | 46.51 | 48.88 | 48.88 |
| Accepted POST from submission | 57.71 | 57.28 | 55.82 | 57.28 |
| First visible answer from POST | 2.69 | 2.49 | 3.54 | 2.69 |
| **First visible answer from submission** | **60.41** | **59.77** | **59.35** | **59.77** |
| Stream completion from submission | 60.56 | 60.19 | 59.92 | 60.19 |

The largest remaining wait precedes model loading. Across these three
launches the GCE insert operation took 14.26–15.47 s. The interval
from the CLI response to Linux was roughly 6.47–7.67 s. The
[boot breakdown](#early-boot-and-provisioning) separates these
intervals. A client with a persistent cloud connection could reduce
the 1.84–1.96 s ahead of insertion. A faster response after insertion
helps only if the client is still blocking the prompt when the model
is ready. All instances and disks were fresh, and model downloads
began after submission.

### Serving while Engram fills

Engram times below start at the guest's first model-load mark. Each
launch counted correctly from 1 to 12 with the stripe incomplete, then
answered `items[::-1]` after direct handoff. The foreground page counts
include the extra vision request on launch 2. That request ran after the
timed text requests and identified the red square correctly. Its answer,
finish reason and top-five probability row matched the earlier native
control. All three guests checked the 288,777,830,400-byte native expert
hole and reported zero SSD payload bytes.

| Measurement | Launch 1 | Launch 2 | Launch 3 |
|---|---:|---:|---:|
| Engram flushed (s) | 160.56 | 175.33 | 174.04 |
| Direct reader active (s) | 160.94 | 175.59 | 174.28 |
| Remote pages / local pages | 3,156 / 276 | 3,493 / 707 | 3,174 / 258 |
| Longest counting pause (ms) | 615 | 363 | 617 |
| Longest slicing pause (ms) | 26 | 27 | 26 |
| Peak engine RSS (MiB) | 168,391 | 168,280 | 168,412 |
| Minimum host MemAvailable (MiB) | 7,110 | 7,197 | 6,997 |
| Peak system Mlocked (MiB) | 26.58 | 26.63 | 26.58 |
| Minimum free VRAM (MiB) | 4,396 | 4,252 | 4,396 |

The [memory samples](../loader/fmx_guest.py) cover loading and the first
requests through handoff. The kernel's RSS high-water mark complements
the 100 ms samples. Linux reported zero VmLck and VmPin on the engine
despite successful CUDA registration. CUDA registered 86,649,504,512
cold bytes once per launch, overlapping a 1,575,225,344-byte pinned
receive slab. Their combined 88,224,729,856 bytes are a lower bound
on simultaneous driver-pinned memory. The worker events completed before
the slab was freed. No fallback host staging was needed for cold hits.

## Certified Iowa archive

The uniform archive's immutable index occupied 767,278 bytes. The
[80 shard records](2026-12-20/fmx1-shards.csv) list object names relative to
the index directory, sizes and checksums. Set `DS41_LEGACY_INDEX` to your
own generation-qualified URI for this layout. The [publication procedure](../loader/README.md#publish-on-c4n)
uses a fresh prefix and publishes the index last.

| Artifact | SHA-256 |
|---|---|
| Index | `6995f66c18fee9d0769799429b844c5cdf1d9cc5c127d212a3556e7b5666ec65` |
| 49,192-byte decoder table | `33ead40c26cc6442a81ea2b447c485b4f1dfdeabb905beb5855ac4d3612b7ec8` |
| 15,360-byte placement map | `07e2fbcfbd46b0933551aeff16c56f5d81367ea5d2567dc7f21b9178a56fd7e4` |

On 2026-12-20 one `c4n-standard-192` Spot VM in us-central1-b fetched
the [pinned 1214 pair's](../../MODEL.md#artifact-identity) routed section
with libcurl and checked all 40 trusted layer hashes in 28.525 s. A fresh
`FASTMX_MERGE_ZERO=1` build (paired width 2, group 1,024, precision 10)
trained, encoded, reconstructed, checked and wrote the archive to tmpfs
in 113.182 s. Compact CPU bytes reconstructed exactly. Paired codes
permitted only the signed-zero normalization 8 → 0. No shards were reused.
Each layer has 131 GPU, 121 compact CPU and 132 cold GPU-coded RAM homes.

The 40 CPU objects total 172,120,521,984 bytes and the 40 GPU objects
85,154,138,112 bytes including their 4,096-byte headers. All upload responses
matched local sizes and MD5 in 100.007 s. A separate generation-pinned
readback checked SHA-256 over all 257,274,660,096 bytes in 95.263 s.
The published index read back byte-for-byte identical. These offline times
exclude provisioning and have no part in the serving clock.

| Home and execution | Count | Payload bytes | Swap padding bytes |
|---|---:|---:|---:|
| Compact RAM, CPU | 4,840 | 86,335,855,104 | 0 |
| Paired RAM, GPU | 5,280 | 85,784,503,040 | 865,001,472 |
| Paired VRAM, GPU | 5,240 | 85,153,974,272 | 821,371,136 |

The index stride is 16,406,528 bytes. A further 1,536 bytes align the cold
partition. Final expert allocations with swaps occupy 172,985,361,152 host
bytes and 85,975,345,408 device bytes, excluding runtime workspaces.

## Matched images and trial method

The original build used `7b68bd0`, based on `5d55bdb`.
The [image bundle](../image/README.md#fmx1-images) SHA-256 is
`fb038e496dd555c73e7dea0387fd78328e2198ffe5852f7934fdb80f20ed097c`.
On the first CPU build, the server linked but a standalone GGUF tool
failed to link against the modified tier. The final bundle excludes it
from the default build. Only the generated CMake file changed. The builder
resumed with that file after checking the new tarball digest. The server
and vision targets linked and both captures passed the runtime manifest
check. Production did not recompile the engine.

| 2016a image role | Archive bytes |
|---|---:|
| Development | 6,468,777,728 |
| Production | 2,210,311,680 |

The [controller](../benchmark/cold.py) uses one fresh Iowa G4 Spot VM
per submission. The first prompt is `Reply with only the result of 17 + 25.`
The engine uses FP8 KV, 131,072 maximum positions, one active slot,
dynamic vision, no drafting, greedy sampling and thinking off. The first
visible answer is the first nonblank answer chunk at the controller.

Provisioning measures the create request through its return. Submission
includes provisioning, guest boot, readiness polling, SSH and the request.
POST starts just before the accepted request. Guest load starts before
resolving either the pinned native pair or the FMX1 index and ends at the
first local health probe showing `loaded=true`. The engine-only interval
starts at server launch. Engram times use the same guest origin as guest
load. Intervals overlap and should not be added.

### First production run

The first production launch in us-central1-b used `fmx-2016a`, Basalt
0.10.0, driver 580.196.07, a 600 W RTX PRO 6000 Blackwell Server Edition
and engine SHA-256
`c6f0ff61d50917e751fea6ed461599c6f1aec3dc2b712613a2e4923a9650bb25`.
With private route tracing and top-five probabilities, the controller
received `42` in one visible chunk after 112.196 s (2.534 s from POST).
The creation call took 18.453 s, SSH was available at 48.187 s and
HTTP first answered at 61.828 s. The guest began serving setup at
11.76 s uptime and resolving weights at 19.219 s. Comparing wall clocks
approximately places the latter 43.55 s after submission.

* The 65.925 s guest load included 13.902 s through staging the native
  non-bulk data, then 6.483 s through starting archive reads. The
  41.732 s transfer included the last GPU copy by 33.831 s. Registration
  then took about 3.7 s. The complete engine interval was 52.023 s.
* The 202,758,032,400-byte Engram stripe flushed at 185.200 s. At
  185.431 s the direct handoff reported 2,743 remote and 689 local page
  reads across 82 batches. Counting from 1 through 12 succeeded before
  handoff with a 520 ms maximum content gap. First-prompt Engram I/O
  accounted for 1,236 ms in the engine's prefill trace.
* Including the vision case, peak engine RSS was 167,505 MiB, minimum
  host MemAvailable was 8,426 MiB and minimum free VRAM was 4,270 MiB.
  Linux Mlocked peaked at 26.6 MiB, VmPin and VmLck at zero. These counters
  miss driver-pinned pages. CUDA registered 86,649,504,512 bytes once and
  used no fallback bounce buffer. The 859,213,824-byte upload slab was
  freed before registration in this build. The engine reported disabling
  its optional checkpoint pool. This run establishes no prefix-reuse claim.
* The native control read the traced union of original experts directly
  into memory (74,713,743,360 host and 44,219,105,280 device bytes).
  Text, stop reasons and all top-five probability rows matched for arithmetic
  (1 position), counting (34), Python slicing (4) and vision (1).
  Both answered `Red` for the synthetic red square. The check covers only
  those fixtures. The native control depends on the trace and has no
  serving-speed interpretation.

### Overlapping the transfers

The `fmx-2016b` pair from `35754a7` uses source digest
`4124b787829d383ad2e1f6f2ed70f931c282f561b2a2fdc5422269cca07f4651`.
The development and production images occupied
6,469,270,592 and 2,210,730,944 archive bytes respectively. Production
ran Basalt 0.10.0, engine SHA-256
`ce2edb295ccec4d11b0c60818548efa01cd5e02cffc5479d48d7b9ff55d5a5f5`,
on the same GPU model and driver in us-central1-b.

On this fresh launch the guest reached `loaded=true` in **24.589 s**.
The arithmetic response was `42` after 73.593 s from submission, 2.490 s
from POST. The stream finished at 74.005 s. It used the same tracing and
native verification as the first trial. The native control matched all
40 returned positions again, including the red image and top-five rows.

| Component | First build (s) | Overlap build (s) |
|---|---:|---:|
| GCE creation call | 18.453 | 17.795 |
| Creation returned to estimated guest uptime zero | 5.88 | 7.18 |
| Guest uptime before boot script | 8.58 | 9.49 |
| Boot script through launcher invocation | 3.18 | 3.13 |
| Launcher invocation through first model-load mark | 7.46 | 8.82 |
| Start of model load through server launch | 13.902 | 0.486 |
| Server launch through expert stream start | 6.483 | 8.086 |
| Expert transfer through both pools | 41.732 | 15.922 |
| Engine launch through local health readiness | 52.023 | 24.103 |
| Guest load | 65.925 | 24.589 |
| First visible answer from submission | 112.196 | 73.593 |

The second row aligns wall clocks approximately. It includes an unobserved
gap between the API returning and guest uptime beginning. The estimated
time from submission through the first model-load mark was 46.41 s.
Systemd reported a 1.945 s kernel, 2.596 s in local cloud-init and
1.379 s waiting for networking. The SSH tunnel opened after 50.029 s,
in parallel with loading. It was ready before the engine.

* The supervisor started the engine with metadata alone. The 11,226,056,512
  dense and vision bytes took 4.699 s during initialization. The drafter
  stayed disabled and sparse. Cold data went first across the CPU shards.
  The last cold reader started the one 86,649,504,512-byte registration
  7.379 s into the engine transfer and completed it in 1.494 s. Warm RAM
  continued filling. The 176 host and 88 GPU workers retried 15 GETs.
  Host readers finished at 14.466 s and the GPU pool at 15.831 s.
* The 1,575,225,344-byte GPU receive slab overlapped cold registration.
  These two known pinned allocations overlapped at 88,224,729,856 bytes.
  Peak RSS reached 168,371 MiB, minimum MemAvailable 7,028 MiB, maximum
  system Mlocked 26.61 MiB and minimum free VRAM 4,248 MiB. Both process
  lock counters remained zero. These Linux and NVML extrema sample every
  100 ms through the vision response. RSS also includes the kernel high-water
  mark. The registration sizes come from successful CUDA calls.
* The full stripe flushed at 172.833 s. At 173.255 s, 3,133 remote
  and 299 local page reads had preceded direct handoff. The counting
  follow-up had a 587 ms maximum content gap while Engram was incomplete.
  The guest checked zero expert payload writes at planning, readiness,
  Engram completion and before native replay on both launches.

The changes include request scheduling, width, timeouts, staging and
registration timing. Fresh hosts can differ. These trials cannot attribute
the speed difference to any one change.

### First untraced launch and boot diagnosis

The `fmx-2016c` build at `f5002df` added application read-ahead and
launcher timing. Its source SHA-256 is
`41cc7ee945148c105d7af282eb34e930b497e139bd89fc76d96c721a9a51d635`.
The development and production images occupied
6,470,681,344 and 2,212,046,784 archive bytes. Production used the
same engine hash and GPU configuration as the overlap run.

The next fresh production launch in us-central1-b used no route tracing or
first-request probabilities. VM creation took 17.439 s, guest load
22.948 s and server launch through readiness 22.653 s. The answer
was `42` after 68.415 s from submission and 2.765 s from POST. The
stream finished at 68.736 s. Last GPU copy and both transfer pools took
15.039 and 15.129 s. There were 13 retries and no expert payload writes.

The 196 MB read-ahead ran at uptime 2.83–3.71 s and again at 6.06–6.09 s.
The launcher recorded 63 ms of imports, yet 6.10 s passed between
the shell's serving mark and model-load start. Imports alone cannot
explain the delay. The API server and native engine then took 7.42 s
to start expert reads. The earlier traced run used a different machine
and had no import breakdown.

Engram completion and handoff occurred at 173.087 and 173.492 s with
3,153 remote and 279 local page reads. The maximum pause in counting
was 500 ms. Through handoff, RSS peaked at 168,430 MiB, MemAvailable
bottomed at 7,000 MiB, system Mlocked peaked at 26.59 MiB and free
VRAM bottomed at 4,396 MiB. CUDA registration and staging matched the
overlap build. This time the controller ended after the slicing follow-up.

### Parallel launcher

The `fmx-2016d` pair from `0b17e75` uses source SHA-256
`11f03462e5124b35942d588384cfcf90311e19cbf1d0bcc3b146879e3d3a765d`.
The development and production images occupied
6,471,186,368 and 2,212,404,800 archive bytes. The engine binary still
matched the overlap build. Read-ahead ran once, from uptime 2.84 to 3.73 s.
The launcher started under the serving account with its explicit video
group at uptime 9.74 s, ready at 9.824 s, and waited for the devices.
The stripe was ready at 12.60 s and model loading began at 12.605 s.
The API module started directly, with fixed package versions checked
at image capture. The delay between server launch and archive reads
fell to 4.18 s. These changes do not isolate a cause for the earlier
pre-interpreter delay.

The first untraced launch of this pair returned `42` after 60.406 s from submission
and 2.691 s after POST. The stream finished at 60.556 s. The guest
reported readiness 18.520 s into loading. The last GPU copy took
13.530 s, the two pools 13.622 s, including four retries. Cold
registration took 1.382 s and overlapped other reads. The counting
follow-up had a 615 ms maximum gap. Engram flushed at 160.564 s and
switched to direct at 160.941 s (3,156 remote, 276 local page reads).
RSS reached 168,391 MiB, minimum MemAvailable was 7,110 MiB, Mlocked
peaked at 26.58 MiB and minimum free VRAM was 4,396 MiB. The same
CUDA sizes applied. Expert SSD payload stayed at zero.

#### Early boot and provisioning

Each create call used the active gcloud login in us-central1-b. The
GCE insert column uses the matching GCE insert operation's insertion and
end times. The next interval includes the client, network and polling.
Only the part **before** insertion can directly bring guest startup
forward. The last two columns align guest UTC and client UTC approximately.
Firmware and loader counters were unavailable. The serial port showed UEFI
and GRUB, with no timestamped split before Linux.

| Build | CLI create (s) | GCE insert (s) | Before + after insert (s) | Return to uptime zero (s) | Submission to boot script (s) |
|---|---:|---:|---:|---:|---:|
| a | 18.453 | 15.309 | 1.952 + 1.192 | 5.885 | 32.918 |
| b | 17.796 | 15.264 | 1.823 + 0.709 | 7.193 | 34.479 |
| c | 17.439 | 14.712 | 1.473 + 1.254 | 6.755 | 33.034 |
| d, launch 1 | 17.648 | 15.162 | 1.835 + 0.651 | 7.673 | 34.791 |
| d, launch 2 | 17.278 | 14.264 | 1.845 + 1.169 | 6.473 | 33.471 |
| d, launch 3 | 18.645 | 15.474 | 1.959 + 1.212 | 6.671 | 32.626 |

For the first d launch, the kernel took 1.875 s, local cloud-init ran at uptime
3.78–6.76 s, DHCP acquired an address at 6.91 s and systemd started
the model service at 9.43 s. Earlier network acquisition alone does
not establish that storage credentials, devices or DNS are ready.
The first SSH authentication attempt failed and gcloud retried. The
guest reported readiness around submission +56.44 s. The SSH tunnel
opened at 57.49 s and POST followed at 57.71 s. The remaining 1.27 s
between estimated readiness and POST could vary independently of the
loader.
