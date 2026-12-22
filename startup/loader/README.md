# Progressive loading on one G4

Use [start-serving](../start-serving) with a matching engine and
[sidecar](sidecar.py). This path streams experts once, writes only the
nonresident portion of the expert section and lets inference use Engram
during its background download. Ordinary complete local packs still work.
The v3 images predate this protocol. Build from the same revision of the
[engine and guest](../image/README.md) to try it.

## Launch contract

1. The guest checks the pinned pair in [stream.py](../../cloud/stream.py)
   and creates both final-size files in a fresh private directory. It fills
   every range outside the two bulk sections, preserving offsets and inodes.
   The expert sidecar checks both headers, creates the persistent
   `.streaming` marker and listens on `$PACK.sock`. The supervisor owns
   `$PACK.sock.ctl`. Only launch this engine after both sockets are ready.
2. [DeepSeek planning](../../basalt/src/models/deepseek41/model.cpp)
   checks the marker before opening Engram, requires direct Engram and one
   GPU, and binds the expert descriptor after placement. For each expert,
   the pack supplies its format, offset and size. The tier chooses its
   permanent home. The engine verifies that the final resident reads agree
   with those homes even when neighboring reads merged.
3. The guest validates the resident ranges and stages their complement
   while the [loader](../../basalt/src/core/loader.cpp) streams resident bytes
   to CPU and GPU destinations. A zero-spill plan for a contiguous expert
   section requires no expert writes. The guest flushes part 1 and publishes
   `experts.ready`. It then fills Engram. The loader waits only for the
   expert gate. Normal model attachment and server initialization still apply.
4. During background staging, [PleReader](../../basalt/src/ngram/ple_reader.cpp)
   sends batches of unique 4 KiB pages to the guest. The usual row cache,
   split-row assembly and layer order apply to prefill and decode. Dedicated
   workers read pages within the completed prefix locally and fetch other
   pages from the pinned object. A page crossing the prefix uses the remote
   source. Background writes can finish out of order, but the prefix advances
   only across whole consecutive writes. After the final flush the next
   uncached request switches the worker permanently to direct local reads.
5. The expert file stays sparse for the lifetime of the process. Keep the
   marker and both services supervised. Discard these files on teardown or
   failure. Never remove the marker to serve them locally. Restart with a
   fresh directory. An engine that ignores the marker could consume zeros.

## Changing the experiment

The [shared reader](../../cloud/ds41_download/README.md) uses libcurl
in newly built images. Native resident workers share one process and
reuse 8 MiB receive slots until the expert gate. Disk staging uses
bounded direct writes by default. Set `DS41_DIRECT_WRITES=0` for buffered
writes. `DS41_ENGRAM_BACKEND` and `DS41_ENGRAM_WORKERS` independently
select the foreground reader and width (default 32). The
[CPU-only measurements](../results/download.md) include controls and limits.

See [diagnosing resident loading](diagnosis.md) for controlled upstream
and full-engine trials. The [measured starting point](../results/resident.md)
is 96 outstanding requests with body reads up to 8 MiB. The guest sets a
common request budget for the engine and the sidecar. Tune it independently
of expert format and placement. The client can receive plain host ranges
straight into their destination even at unaligned offsets. CUDA events
protect staging buffers during asynchronous GPU copies.

The [native reader](../../cloud/stream.py) checks the 1214 pack identity
and the two [generation pins](../../cloud/README.md#configure-your-project)
for your bucket. A new pack
must match the guest's two-part layout (experts first, Engram second) and
the model's supported tensor and row formats. The placement controls are
the Basalt arguments in [start-serving](../start-serving). The transport
has no ranking, expert stride, bit rate or per-tier count.

In streamed mode the tier preserves the original GPU and RAM homes.
Temporary GPU copies can come and go. For a pack that spills, mapped disk
misses use the existing CPU fallback and prefill reads only initial file
homes. This avoids overwriting unbacked RAM. Repeated misses can cost more
than the full local pack's adaptive cache. Measure this separately from
zero-spill operation. Foreground Engram pages may be downloaded again
as the background transfer catches up. The first implementation uses one
HTTPS range per missing page, which can be expensive on long prompts.

## Integrating the next archive

### Publish on C4N

Set [`BUCKET` and both native generation pins](../../cloud/README.md#configure-your-project)
on the controller and on the CPU guest. Use the [FMX1 storage contract](../../quant/fast/README.md#storage-contract)
and [CPU guest setup](../../quant/cpu.md). The [row-aligned archive](../../quant/fast/wave3.md#archive)
and [earlier uniform archive](../results/fmx1.md) are separate generations
under different prefixes. The commands below reproduce the row layout. Make one
fresh placement map per layout. With NumPy on the controller, this uses
the shipped ranking and leaves all remaining experts compact. Adjust the
two counts when publishing another placement.

```bash
set -euo pipefail
umask 077
private=$(mktemp -d)
python3 -B - "$private/cold.map" 131 108 <<'PY'
from quant.fast.plan import build_plan, ranks
import sys
gpu, cold = map(int, sys.argv[2:])
placement = build_plan(ranks(), gpu, cold)
with open(sys.argv[1], "xb") as f:
    f.write(placement.tobytes())
PY
prefix="gs://$BUCKET/fmx1/NEW-UNUSED-PREFIX"
python3 -B cloud/publish-fmx sessions "$prefix" "$private/sessions.json" --zero-signs
```

Transfer the private sessions file (mode 0600) and map over SSH to a fresh
private directory on the reader-only guest. Copy the build inputs listed in
[quant/fast](../../quant/fast/README.md#make-the-archive), plus
[the publisher](../../cloud/publish-fmx) and [metadata reader](fmx.py).
The URLs grant create-only uploads and must stay out of logs. Build on the
boot disk with the weights and archive on the private tmpfs.

```bash
set -euo pipefail
umask 077
mountpoint -q /mnt/quant
work=$(mktemp -d /mnt/quant/fmx-XXXXXXXX)
bash cloud/ds41_download/build
g++ -std=c++20 -O3 -march=native -fopenmp quant/fast/pack.cpp -o pack
python3 -uB quant/fetch.py "$work/native" --numa --backend curl --verify
export OMP_NUM_THREADS=192 OMP_PROC_BIND=spread OMP_PLACES=threads OMP_WAIT_POLICY=PASSIVE
FASTMX_MERGE_ZERO=1 ./pack "$work/native" "$work/archive" cold.map 0 2 160 10
python3 -uB cloud/publish-fmx upload "$work/archive" sessions.json index.json cold.map --swap-stride 16406528
python3 -uB cloud/publish-fmx verify index.json
sha256sum index.json
```

The offline sign object makes 81 objects to verify before publishing the
index. Omit `--zero-signs` for uniform groups or unnormalized packets.
Check the complete 15,360-expert reconstruction, verified byte totals and
placement. Copy only `index.json` back to the controller, compare its hash,
then publish it last. Keep the exact generation with the run.

```bash
gcloud storage cp --if-generation-match=0 "$private/index.json" "$prefix/index.json"
generation=$(gcloud storage objects describe "$prefix/index.json" --format='value(generation)')
export DS41_FMX_INDEX="$prefix/index.json#$generation"
```

### Stream into Basalt

The [FMX1 image](../image/README.md) is the default. The [supervisor](fmx_guest.py)
requires a generation-qualified index. The version 2 index pins the original
1214 pair and each shard. It embeds the exact decoder table, signed-zero policy,
layer-major (encoding, home, execution) triples, shard offsets, sizes, checksums
and optional swap stride. Offsets include the 4 KiB shard header. The difference
between adjacent offsets gives the aligned source length. The guest materializes
only the metadata in a fresh private directory. Use a trusted certified index.
Startup checks exact ranges and format bounds and skips the offline hash pass.
Use a matched loader and engine for length 160. In the [first cold
trial](../../quant/fast/wave3.md#cold-start) Linux killed the engine while
several GiB of writes were still dirty. Planning can pin expert memory
before the engine checks the dense read marker. On row archives the
supervisor opens a separate `O_DSYNC` descriptor for drafter, dense and vision
writes. Each of the 64 workers completes its 8 MiB write before the next
download. The pages stay available for cached reads and can be reclaimed
under pressure. The supervisor flushes part two before publishing
`.dense.ready`. With the optional model edit it finishes the edit and
flush before launching Basalt to keep the edit workspace separate.
The stock 2016d images only understand the earlier uniform layout.
The loader checks the offline sign descriptor and never fetches the
object for serving. Its bits have no effect on MXFP4 products.

The row profile runs DSpark with an eight-row window, suffix drafting,
32 draft experts and tile 16. Planning needs two 8 MiB blocks up front,
the drafter directory and the block containing its mask embedding in the
main weights. The supervisor checks each against its pinned SHA-256 before
publishing `.dspark.plan`. The remaining drafter weights stream during
engine startup. The supervisor hashes the full 7,959,266,880-byte section
while downloading the main weights and vision projector. A mismatch fails
the boot. Only after a successful check and flush can it publish
`.dspark.ready`, followed by `.dense.ready`. With `--plain` or the earlier
uniform archive the drafter stays sparse.

The [adapter](../../basalt/src/fmx/fmx_load.inc) starts during tier
planning. Basalt waits for `.dense.ready` before queued tensor reads
and requires `.dspark.ready` when drafting. The
[shared libcurl readers](../../cloud/ds41_download/transport.hpp) interleave
shards and fill cold RAM first. With compact GPU slots the engine pins
cold RAM and the compact prefix in [page-aligned batches](../../basalt/src/fmx/fmx_read.hpp).
Each download can start once its whole destination has been registered.
Regular slots stay together so an oversized packet cannot shift the next
page boundary. A swap must fit in the same registration as its original
slot. The CPU tail stays pageable. The earlier uniform placement normally
registers cold RAM after its last span passes validation.
The retry policy gives slow requests 2, 4, 8 and finally 120 seconds.
Each retry must replace the entire unpublished destination. Each GPU worker
owns one pinned slot sized for the largest GPU span. Its event must complete
before reuse and before publication. The permanent GPU slot and cold RAM slot
hold `max(source_length, swap_stride)` bytes. Compact and dense CPU spans keep
their original lengths. A missing or zero stride or the controller's
`--no-swap` selects the unpadded path. Cold storage begins on a separate
4 KiB page. Where cold registration is unsupported
or runs out of memory the engine disables promotion and uses bounded staging.

The native expert holes have no spill plan, writer, or file fallback. The guest
requires swap off, checks for data in the hole with `SEEK_DATA`, and monitors
the engine and foreground service. Engram keeps the normal control socket and
direct handoff. On the FMX1 image only, the data socket carries a private
handshake. The engine sends five LE64 words (index generation, stride, RAM
allocation, GPU allocation, native-control flag). A matching supervisor replies
with an LE64 byte count and a short-lived reader token. After all copies the
engine sends eight LE64 words on 1221m (host payload, device payload, GPU receive slab,
microseconds through the last GPU copy, microseconds through both pools,
registered cold bytes, completed range count and retry count). The loader joins before exposing any slots.
For parity the controller replays traced IDs using the original pinned native
ranges in memory after the resident engine stops. An unseen route fails.

## Elastic Engram cache

The [row service](elastic.py) runs on the serving G4. When the drafter
is enabled, the engine groups both Engram layers for the anchor and
the selected DSpark or suffix proposal before verification. An incorrect
proposal can populate the existing demand cache with genuine rows. Only
the model's normal verification can commit output. The engine resolves
the next window against the accepted token history.

Once dense writes finish, the loader overlaps the first 392 MiB of the
priority archive with the remaining expert transfers. It waits for expert
registration before growing further. Neither readiness nor serving waits
for this cache. The manifest
binds a pinned generation to the native pack and Engram section digests.
The loader verifies the 128 MiB row ID to rank index and each 16.5 MiB
slab before use. On a miss it reads the completed file prefix or the
exact row from the original generation. A split row uses one source.
The foreground can race slow cloud reads on separate connections.

The cache targets 3.5 GiB of available host RAM, budgets in-flight blocks
and requires another 192 MiB to grow. It unmaps low-priority slabs first.
The first 16 slabs can use 384 MiB of that margin. Before a long prompt
borrows host RAM, the engine synchronously requests room for up to 3 GiB
above the planner's own 3 GiB floor. The planner still checks available
memory. Growth resumes after allocation, when Linux counts the actual loan.
The local flush releases the extra cache and the next miss switches to
the native direct reader. Legacy images and plain mode retain page reads.

DSpark can propose five positions. The greedy path keeps its original
argmax and uses the existing sampler scratch to rank four possibilities
per position for prefetch. Sampling mode reuses its proposal distribution.
The engine ranks the short token sequences shared by up to 1,024 possible
paths and sends only the most promising row IDs as hints. The guest
skips known rows and caps outstanding predictions at 128. A pending
prediction never blocks demand. Only completed, exact native bytes can
satisfy a later request. The [request budgets](../results/storage.md)
apply across the whole guest lifetime. Predictions and duplicate reads
are each limited to 10,000 single attempts. Slab downloads are limited to
768 with up to two attempts each. All three also spend from the
[shared allowance](../README.md#storage-cost-per-launch) immediately before
each remote attempt, including cache metadata, header and index reads.
Exhaustion preserves verified slabs and the mandatory read path.

### Prepare a priority archive offline

1. Extract the pinned 1214 `meta` section. Run
   `python3 -B quant/fast/engram.py /private/path/meta /private/path/rank.bin`
   with NumPy and tokenizers. The ranker uses the pinned public application
   instructions and manual, then normalized 2–4-gram frequency from the
   [development split](../../quant/fast/workload/README.md). Every chosen
   n-gram contributes both layers' eight heads, with duplicate rows removed.
   The held-out split excludes the training trees, articles and repositories.
2. On a private CPU builder in Iowa with the read-only model account, use
   [publish-engram](../../cloud/publish-engram) with the rank file, a private
   create-only resumable upload session file and `--sha256` set to the
   ranker's digest. Use the same capability mechanism as
   [publish-fmx](../../cloud/publish-fmx) and keep the session outside Git.
   The builder checks the entire native table against its section SHA-256,
   gathers rows by rank and checks the uploaded object's length and MD5.
3. Match the returned object name and header digest to the constants in
   [elastic.py](elastic.py) before capturing the image. Set the controller's
   `DS41_ENGRAM_GENERATION` to the verified object's generation. Leave it
   unset to skip the priority archive and use native rows directly.

## Wire protocol and checks

For the native progressive image both Unix sockets use little-endian unsigned 64-bit fields, one request per
connection. Failure closes the connection. Require the exact response length.

| Socket | Request | Success |
|---|---|---|
| `.sock.ctl` before loading | 1, count, then (absolute offset, length) pairs | byte 1 after plan validation |
| `.sock` | absolute expert offset, length up to 8 MiB | byte 1 and data |
| `.sock` | 0, 0 | byte 1 after `experts.ready` |
| `.sock.ctl` after plan | 2, count, then aligned absolute offsets in part 2 | byte 1 and ordered pages, or byte 2 for direct reads |
| FMX1 `.sock.ctl` during fill | 3, count, then unique Engram row IDs | byte 1 and 264 bytes per ID in order, or byte 2 for direct reads |
| FMX1 `.sock.ctl` before and after planning | 4, reserve (1 or 0) | byte 1 after the cache updates its budget |
| FMX1 `.sock.ctl` with predictions | 5, count, hint count, row IDs, then hint IDs | Same as 3, with no reply bytes for hints |

Run `startup/check` from the repository root. Tests exercise the native
socket client and real PleReader against a sparse fixture, mixed page
sources, duplicate and crossing rows, partial replies, handoff and invalid
plans. The macOS test uses buffered POSIX reads. Live checks should record
`expert_plan`, `expert_spill_ready`, the streamed byte count, `engram_pages`,
first visible content, `engram_ready` and `engram_direct`. Verify answer
quality and gaps during a longer stream as well as after handoff.
