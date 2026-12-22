# Diagnosing resident loading on a G4

Start with the [guest contract](README.md) and [measured trials](../results/resident.md).
Keep the pack generation, expert placement, request, context, optional
features and background schedule fixed when testing a transport change.

## Read the logs before tuning

* Subtract guest `stage_start` from `metadata_dense_ready`. This is an
  early transfer of the other sections into the two pack files. It precedes
  the engine, any expert contention and the final flush. If it also slows
  down, investigate the host and upstream transfer before tuning CUDA.
* Match `expert_plan.resident_bytes` with the loader's streamed bytes and
  the sidecar's `ds41 resident` report. The sidecar counts completed
  responses, excluding metadata, spill and Engram. Its header time
  includes connection setup and retries. The gRPC reader reports time to
  first payload here. Send time includes waiting for the engine to receive data.
  CPU seconds sum thread CPU during requests.
* In the engine's `ranges` line, `active` is the sum of elapsed socket
  calls divided by load time. It includes local queueing. A value near
  `workers` means keeping more requests in flight may help. Compare the
  mean with p50, p95, p99 and max. A single slow request near the end can
  extend the load even when the median looks excellent.
* Estimate useful GiB/s as mean GiB per request times average active
  calls divided by mean seconds per call. Include short tails of variable
  blobs. The reported rate divides remote expert bytes by the whole
  timed load, which also includes local dense reads. `pinned` is the
  loader's staging allocation. `staging_wait_worker_s` sums waits to
  reuse copy buffers across workers. It is neither total CUDA time nor
  seconds to add to wall time.
* Compare the resident load with `expert_spill_ready` and the loader's
  actual spill wait. Making resident reads faster can move the bottleneck
  to disk staging. Keep time to visible text, output correctness, peak
  memory and stalls in the decision. A zero-spill pack changes this tradeoff.

## When the quant or placement changes

Count requests from the final load plan. For plain copies, each resident
range of length L contributes `ceil(L / 8 MiB)` requests. Adjacent host
reads can merge when both the file and destination are contiguous.
Separate device allocations keep separate requests. An expert shrinking
across a request boundary can save a whole round trip. A smaller artifact
that scatters its reads may save fewer round trips than expected.

Compare two estimates on a new plan. Divide the new resident payload by
the measured effective GiB/s for a bandwidth estimate. Multiply the new
request count by observed mean latency and divide by average active
requests for a latency estimate. Treat both as hypotheses. If their
predictions differ a lot, sample the actual range-size distribution
before choosing a pack layout. With zero spill, the guest starts Engram
earlier, so include its background traffic in that comparison.

## Screen the upstream path

Use the [standalone CPU comparison](native/README.md) to compare Requests,
libcurl and gRPC on identical ranges or to time a priority subset of a
proposed pack. It uses a fresh client per case and checks the whole sample.
The probe below measures warmed readers and optional background traffic.

On an isolated Linux test G4, copy [probe.py](probe.py) beside the same
[stream.py](../../cloud/stream.py) used by the guest. The caller needs
the model reader service account and write access to the scratch directory
when using `--scratch`. Use the same scratch owner throughout the probe. Stop serving and other transfers first. The
probe never launches CUDA. It reads real model data and incurs storage
requests. Choose a sample large enough for several waves per worker.

```bash
python3 -B probe.py --gib 24 --offset-gib 32 8x4x8x0 8x4x8x8192 8x4x8x8192 8x4x8x0
python3 -B probe.py --gib 24 --offset-gib 96 --scratch /mnt/ds41 8x4x8x0 16x4x8x8192 24x4x8x8192 8x4x8x0
```

Each case sets processes × threads per process × MiB per GET × KiB per
HTTP body read. Zero selects Requests' normal response assembly. Each
thread warms one connection, then takes work from a common cursor.
Header and body arrays are p50, p95, p99 and maximum in milliseconds.
`cores` measures thread CPU seconds per second. `sample_xor` is only a
quick consistency check over the first eight bytes per range at equal
offset, sample and range size. It cannot verify the full contents.

With scratch enabled, 32 other workers fetch Engram into a temporary
file. The concurrent rate counts bytes accepted by buffered writes during
the foreground interval. It can exceed sustained NVMe throughput. The
final flush and worker setup lie outside timing. Repeat the old setting
at the end and reverse order on a disjoint sample. A change between
identical controls is evidence of variability. It does not identify a
specific cache, storage backend or VM limit.

## Confirm in the engine

Use a disposable dev guest with the tested engine and scripts installed.
Leave autostart disabled, prepare the four blank devices with the
[existing scratch guard](../../cloud/scratch) and give `ds41` ownership
of the mounted scratch root and write access to the empty
`/var/log/ds41/events.jsonl`. Copy [resident.py](../benchmark/resident.py)
and [cold.py](../benchmark/cold.py) to `/opt/ds41/`. Run one trial at a
time with port 8080 free. Use a fresh systemd service for each trial so
all child processes stop at the end. Save the output outside Git.

```bash
sudo systemd-run --quiet --collect --wait --pipe --uid=ds41 --gid=ds41 \
  --property=SupplementaryGroups=video --property=LimitMEMLOCK=infinity \
  --property=RuntimeMaxSec=850 --property=TimeoutStopSec=10 \
  --setenv=PATH=/usr/local/cuda-13.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --setenv=DS41_RESIDENT_WORKERS=96 --setenv=DS41_DOWNLOAD_BACKEND=curl \
  /usr/bin/python3 -B -u /opt/ds41/resident.py
```

The trial runs the real guest entry, checks a public greedy prompt, and
times launch through first visible content on guest loopback. Provisioning,
scratch setup and compilation are excluded. It samples host MemAvailable
through readiness. Network receive bytes cover all non-loopback interfaces,
including the other staging work. The probe leaves its private home,
logs and partial model on scratch. After the service stops, move only that
trial's `models` directory to a fresh name on the same filesystem and run
`sync -f /mnt/ds41` before repeating. Check available space before each
run. Never start the next trial from those sparse files.

Vary `DS41_RESIDENT_WORKERS` in multiples of four from 4 through 128.
Native transfers use a single sidecar worker process. Set
`DS41_RESIDENT_AFFINITY=physical` to try one allowed hardware thread per
core in that service only. The default inherits CPU affinity. For a Python
control, set `DS41_DOWNLOAD_BACKEND=python`. Every four requests then
add a sidecar process. Each engine worker can also
need two 8 MiB raw buffers plus conversion staging. Watch the actual
memory floor before changing the resident budget. The body read setting
`DS41_RESIDENT_BODY_KIB` ranges from 0 to 8192. It affects only Python
resident reads. Keep the
number of outstanding requests separate from response assembly when
investigating the cause of an observed change. Use the same binary for
all cases, bracket candidates with controls and verify the streamed bytes
and output on every trial. Delete the temporary VM and verify its disks
are gone when finished.
