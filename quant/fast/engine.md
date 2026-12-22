# Run the FMX1 expert tier in Basalt

[Archive preparation](README.md) · [Cloud operations](../../cloud/README.md#spot-capacity-and-quotas) · [Native checkpoint](../../MODEL.md)

Build the current tracked `basalt/` tree directly on the G4 with CUDA 13,
Linux x86-64, GCC 13+, OpenMP and the usual Basalt dependencies. Streaming
also needs the libcurl development headers and the [shared reader](../../cloud/ds41_download/).
Use the [image builder](../../startup/image/README.md#fmx1-images) or copy
the checkout to a private development guest. Keep the launcher, binary
and Python environment together. The default CMake configuration is native.
Even an FMX1 build uses native tiers when `FASTMX_DIR` is unset.

```bash
cd basalt
export PATH=/usr/local/cuda-13.0/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=deepseek41 -DBASALT_FMX1=ON
cmake --build build --target basalt -j 8
sha256sum bin/basalt
```

FMX1 owns one foreground session on one card. For production use the
[serving command](../../startup/README.md#serve-on-a-g4) or the
[cold verification](../../startup/README.md#stream-the-certified-fmx1-archive).
For historical comparisons see the [2016d procedure](#streaming-on-2016d). For local
[packer](pack.cpp) files add `-DBASALT_FMX1_STREAM=OFF` at configure time.
Verify both native parts and the archive before launching the local runner.

```bash
export FASTMX_DIR=/mnt/ds41/archive
export FASTMX_KERNEL=2 FASTMX_STAGE=8 FASTMX_CHUNK=256
test "$(cat "$FASTMX_DIR/complete")" = FMX1
```

## Check parity, then measure

Use the [rotating workload](workload/README.md) for user-facing latency
comparisons on a loaded server. Keep the fixed cases below for native
parity, tracing and reproducing historical measurements.

Use a fresh tag for each run. Each [trial](run.py) starts a loopback
server on a free port, drives the public prompts and stops the server.
The trial writes private responses, timing samples and logs under
`/mnt/ds41/<tag>`. Preserve stdout and stderr separately outside Git.
All runs below use the same binary and archive. The archive determines
the arithmetic for each expert. The streaming path through eight rows can dispatch
some CPU1 work to the card using the CPU rounding and reduction order.

```bash
python3 -uB quant/fast/run.py resident01 --trace | tee /mnt/ds41/resident01.jsonl
python3 -uB quant/fast/run.py oracle01 \
    --oracle /mnt/ds41/resident01/routes.csv --compare /mnt/ds41/resident01 \
    | tee /mnt/ds41/oracle01.jsonl
python3 -uB quant/fast/run.py mixed01 --suite mixed --input-target 1024 \
    | tee /mnt/ds41/mixed01.jsonl
```

* **Resident** loads compressed GPU experts and compact CPU experts.
  The local runner defaults to the packed CPU dot and an explicit restore
  for GPU experts. Prefill restores into a ring on the copy stream and
  preserves logical order through the native pointer arrays.
* **Oracle** preloads only the native expert union from a previous trace.
  Missing routes fail. This checks native arithmetic and provides a speed
  reference with advance knowledge of the requests. Use short suites to
  fit the active set. In cold mode the oracle keeps original weights that
  exceed the GPU cap in RAM and copies those needed by the GPU without
  changing arithmetic. Use that mode only for parity. A trace can be cut at a complete
  response's `trace_bytes` boundary for a matching prefix.
* **Native** uses `--native` instead of `--oracle` for a file-backed
  reference with arbitrary routes. Reads, page faults and GPU uploads
  make this a correctness control. Both reference modes use the original
  native weights and bypass both codecs.
* **Comparison** checks the full visible answer, returned log probability
  rows including the top five alternatives, and finish reason. Keep the
  same prompts, limits, prefill policy, placement and sampling flags.
  For speculative parity, add `--spec 3 --reproducible` to both trials
  to hold policy costs fixed. Measured costs can change verification
  widths and the oracle's required routes. Confirm the draft counters in
  the response. `--no-logprobs` is for throughput runs only.

The default suite is arithmetic, counting and slicing. `--suite mixed`
covers code, prose, reasoning and structured output. `--suite all` runs
both. `--suite long` measures a CSV programming prompt near 1,024 input
tokens. `--input-target N` sizes it with the guest tokenizer and appends
it to other suites. Check actual prompt tokens in `usage`. `--limit N`
overrides the output cap. The default 131,072-position ceiling says
nothing about actual prompt length or long-context stability.

## Six-row verification and cold transfers

For a paired archive built with 131 GPU experts per layer and normalized
zero signs, test the six-row DSpark configuration with dynamic vision.
The runner appends a 384 × 384 red image after the text cases. The
`--text-only` switch keeps dynamic vision enabled but omits the image.
`--prefix N` limits the number of cases before that optional image.
`FASTMX_VERIFY_GPU=1` checks every CUDA reconstruction against the scalar
decoder at startup, including cold experts. Omit for load timing.

```bash
export FASTMX_STAGE=4 FASTMX_CHUNK=256 FASTMX_KERNEL=2
FASTMX_VERIFY_GPU=1 python3 -uB quant/fast/run.py zero06 --suite all \
    --trace --spec 6 --reproducible --draft-log --vision
```

With a map containing type 3, set `FASTMX_COLD=pin` for direct CUDA
registration, or `stage` for a pageable source copied to a bounded pinned
buffer. Each cold expert has a logical GPU slot. Warm experts still use the
CPU. `FASTMX_COLD_SLOTS` controls compressed scratch (1–36, default 6).
`FASTMX_COLD_OVERLAP=1` restores the hot group while the transfer stream
uploads cold payloads. Extra groups wait for scratch reuse events.

```bash
export FASTMX_DIR=/mnt/ds41/cold FASTMX_COLD=pin FASTMX_COLD_OVERLAP=1
python3 -uB quant/fast/run.py cold06 --suite all --trace --spec 6 --reproducible --draft-log --vision
FASTMX_SWAP=1 python3 -uB quant/fast/run.py swap06 --suite all --trace --spec 6 \
    --reproducible --draft-log --vision --compare /mnt/ds41/cold06
```

The optional swap policy works only on registered memory. It tracks decayed
per-layer counts over 64 decode windows per half-life. An uploaded expert
can replace an inactive GPU expert when the score advantage reaches
`FASTMX_SWAP_THRESHOLD` (default 2). `FASTMX_SWAP_STRIDE` sets the padded
slot size (16,406,528 bytes by default, multiple of 256). Oversized experts
remain fixed. The evicted compressed payload goes back to pinned RAM. A
device copy retains the uploaded payload. No re-encoding takes place.
Run with the same original `FASTMX_SWAP_PROFILE` ranking on the guest. The
default profile is `/opt/basalt/data/profiles/deepseek41-40x384.prof`.
Compare per-request transfer counters and CPU/GPU padding together.
That policy moves paired experts, which always use GPU arithmetic.

The [foreground path](foreground.md) has a second set of eight slots per
layer for frequently used CPU1 experts. The streamed row loader takes the
space from low-ranked paired slots. With drafting off it keeps more of the
paired weights on the card. CPU1 retains its original arithmetic on both
processors. Scores halve every 16 windows and a move requires a lead of
two over an inactive slot. Each direction has one spare so the current CPU
read can finish. The loader reports original archive payloads to the
supervisor and logs physical transfer totals separately.

For registered row archives the router also predicts one transfer and
one CPU cache warm-up during attention. The default 7 MiB prefix fits
about 130 µs at 56 GB/s. Only a pointer match with the definitive route
uses the bytes. Set `FASTMX_PREDICT_MIB=0` to disable both hints. Set
`FASTMX_COMPACT=0` to disable the CPU1 placement, registration and hints.

## Memory and diagnostics

* `FASTMX_STAGE` controls the experts per FMX1 prefill batch, 4–32, default
  4. `FASTMX_CHUNK` controls the short-prompt workspace, 256–1,024,
  default 1,024. Smaller buffers make room for a drafter at a possible
  prefill cost. `FASTMX_STEP` changes the short-prompt cutoff for using
  decode windows, default 12. This can change rounding.
* `run.py --window N` sets the width available to short prompt windows.
  The larger of this value and `--spec N` sets `FASTMX_WINDOW` (1–8).
  One session tops out at eight rows, even though the tiled FMX1 engine
  accepts up to 16. For eight-row verification use `--spec 8` with suffix
  drafting enabled. DSpark supplies at most five drafts. With the row
  archive it offers the whole block and verification prices each additional
  row at 25% of a one-row round until observations replace that estimate.
  Reproducible runs keep that price. Packed windows
  above six require fusion or an explicit tile, e.g. `FASTMX_TILE=16`.
  Fused launches split at 36 routed entries and eight tokens per expert
  group. Compact GPU products use the CPU's rounding and reduction order.
  Keep the same width and chunk sizes on both sides of a parity comparison.
  Changing prompt chunk boundaries can change greedy answers.
* `FASTMX_KERNEL=3` specializes restoration for paired `2-1024-10`.
  `FASTMX_TILE` limits the experts in one decode launch (6–36). With
  explicit restoration each slot costs 18,800,640 bytes and prefill
  can reuse two stages when they fit. The [fused kernels](../../basalt/src/fmx/fused.cu)
  consume paired packets directly and need no restored-weight slots.
  With cold overlap, fusion defaults on for multi-row streaming with
  this layout. The row archive uses separate 160/144 kernels for all
  widths, including plain decode. Set `FASTMX_FUSED=0` for the restore control. Use
  `FASTMX_BALANCE=0` to disable CPU1 spillover for fused windows.
* `FASTMX_COMPACT=1` defaults on in pinned multi-row mode and for
  fused one-row streaming with the new CPU1 placement.
  Register a page-aligned prefix of CPU1 beside the cold slab before
  host downloads. With swaps enabled, the streaming row loader orders
  that prefix by expert rank across layers so late layers can use PCIe.
  Send the remaining CPU1 packets through the pinned staging buffers.
  The CUDA unpacker feeds native prefill MMQ in both cases. Unsupported
  formats and unregistered cold RAM use host expansion.
* `FASTMX_MAX_CHUNK` caps long speculative prompts at 8,192 by default.
  The planner halves the cap if the workspace or host headroom is
  insufficient. With swaps enabled, it can move up to about 3 GiB of
  whole paired slots to pinned RAM until prompt completion. The
  compressed prefill ring uses `FASTMX_AHEAD` buffers (2–6, default 4)
  from 4,096 rows up. It reuses speculative work only when actual routes
  agree with the predicted first group. Shorter chunks use two buffers.
* `--trace` records private route IDs by layer. A `p` line holds a
  prefill batch. A `d` line holds the row count followed by six route
  IDs per row, including any prompt windows and rejected drafts.
  `--draft-log` requests Basalt's per-window diagnostics. Time the
  final configuration separately without diagnostic tracing.
* `first_content_s` and `p95_chunk_ms` use arrival times for nonempty
  text events. `p95_token_delivery_ms` uses each returned token's
  log probability event. Positions in a burst share a timestamp. These
  are client delivery metrics. Use `timings` for engine decode rates.

Check the `fastmx ready` log line for actual host, device and scratch
bytes. Basalt's diagnostic tier flag seeds the planner only. Its legacy
`file` count labels off-card positions. The resident run closes every
archive after loading, bypasses the native file tier and its read-ahead,
and uses the original pack for the remaining model data.
The guest checks offsets, placement, layout and the completion marker.
Use only trusted, verified bundles and keep `tables.bin` with its matching
shards. Structural checks cannot detect all data corruption.

Check the resident trial's `watched` and `observed` events. Linux
`mincore` samples both tiers and just the expert region of the original
pack after cache eviction. Inotify checks ordinary archive reads and
writes during inference. Neither detects every possible file access.
Engram and other nonexpert reads still contribute to RAID counters.
Verify that each trial reaches `complete` before using its results.

## Warm trials on a row guest

On a disposable benchmark VM, set the [bucket and native pins](../../cloud/README.md#configure-your-project)
in the benchmark shell. Export `DS41_FMX_INDEX` for `--archive row` and
`DS41_LEGACY_INDEX` for `--archive 2016d`. Include the index used at boot
if different. Each value must be a generation-qualified `gs://` URI.

Wait for the direct Engram handoff before
stopping its `ds41` service. Keep the staged native pair. The [warm
runner](longctx.py) accepts the verified DSpark marker from production
and checks its digest against the pack. With the lab and serving account
set up as below, run the installed binary with `--archive row --kernel 3
--short-chunk 1024 --cache-mib 512 --suite all --vision` plus either
`--spec 8 --tile 16` or `--spec 0`. Use a fresh tag for each run.

## Streaming on 2016d

Use a private [2016d development guest](../../startup/image/README.md#fmx1-images)
and the [certified index](../../startup/results/fmx1.md#certified-iowa-archive).
Follow [G4 ownership and deletion](../../cloud/README.md#spot-capacity-and-quotas). The original image binary refuses
drafting in streaming mode and the stock launcher skips the drafter. Keep
the original images intact. This test uses a disposable guest rebuild.

1. Freeze one [workload](workload/README.md) outside Git before launch.
   The [direct build comparison](phase2.md) used seed 973214923 for
   `draw.json` and its edit slice. For the historical lookup and long
   histories use seed 3370006571 with the default, 129024 and 260096
   token history targets. Copy the plans and this `quant/fast` directory
   to a private `/mnt/ds41/lab` owned by `ds41`.
2. Let the usual FMX1 autostart finish, wait for `engram_ready`, issue the
   arithmetic fixture and check `engram_direct`. Stop the guest's `ds41`
   service. Set `PYTHONPATH=/opt/ds41` and use the guest Python with the
   loader dependencies. Run `python3 -B quant/fast/longctx.py stage` as `ds41` in the
   lab. This fills only the native DSpark extent and checks its SHA-256.
3. Copy the tracked Basalt sources to the disposable dev tree. Preserve
   its toolchain and environment. For `--archive row`, also install the
   matching [index reader](../../startup/loader/fmx.py) at
   `/opt/ds41/loader/fmx.py`. Use a fresh build directory after switching
   window sizes or extracting sources with preserved timestamps. Use the CMake commands above in
   `/opt/basalt`, saving each binary next to its vision executable in
   `/opt/basalt/bin`. For layer traces configure with
   `-DBASALT_FMX1_PROFILE=ON` and pass `--profile` to the runner. Turn it
   back off for timing. The original source adapter for historical controls
   lived in an earlier development commit (`79e8ca4`, omitted from this single-commit export). Do not build during a model load.
4. Run as `ds41` with video group, unlimited memlock, core dumps disabled
   and a private home. Use one process at a time. The trial starts a fresh
   server on guest loopback, restreams experts into final homes, checks the
   expert hole and warms up with arithmetic through direct handoff.
   Keep the combined log next to each run. Exit 2 with a complete event
   indicates a content flag. Inspect the replies.

```bash
cd /mnt/ds41/lab
umask 077
set -o pipefail
trial() {
    local tag=$1
    shift
    python3 -uB quant/fast/longctx.py "$tag" "$@" 2>&1 | tee "$tag.log"
}
base=(--engine /opt/basalt/bin/base --archive 2016d --kernel 3 --short-chunk 1024 --spec 6 --tile 16)
row=(--engine /opt/basalt/bin/candidate --archive row --kernel 3 --short-chunk 1024 --spec 8 --tile 16)
trial before "${base[@]}" --plan draw.json --cache-mib 512
trial after "${row[@]}" --plan draw.json --cache-mib 512
python3 -B quant/fast/workload compare before/workload after/workload
trial ctx128 "${row[@]}" --plan long-129024.json --vision --cache-mib 512
trial ctx260 "${row[@]}" --plan long-260096.json --context 262144 --vision --cache-mib 512
python3 -B quant/fast/longctx_report.py --tables . before after ctx128 ctx260
```

The default archive is still `2016d`. The [row results](wave3.md) used
the same profile and `--swap-threshold 2` with a different cold count.
The runner uses `--reproducible` unless `--adaptive` is set. Use adaptive
timing only for performance trials. Set `--spec 0` and omit `--tile` for plain decode.

For a numerical change, use `--trace --vision` on the reference path,
`--oracle REFERENCE/routes.csv --compare REFERENCE --vision` for the
native union and `--compare NATIVE --vision` on the candidate. Omit
`--tile` on the native union and match the archive and window throughout. Replace
the capitalized names with private run directories. The comparison
checks every returned position, the full answer and finish reason.

For a shared prefix check, use a routine draw whose first two conversations
share a full first system chunk. Run both engines with `--archive row`,
`--plan draw.json --resume-check --max-chunk 8192 --cache-mib 512 --prime-root`.
Use a reference without shared-prefix reuse first. Give the candidate
`--compare REFERENCE`. This checks the preceding chat, prompt, chunk sizes,
cache accounting and returned probabilities. With a RAM conversation cache
and no idle expiry, one exact first chunk can be retained if all its rows
stop at the last compressor before any draft tap. This partial state is
private to that server, yields space to parked conversations and leaves
on cache clear. Media requests and shorter or changed prefixes recompute.

For an isolated chunk question use `--plan flip.json --resume-check
--max-chunk 8192` with the same cap on both sides. A full history can
touch nearly all 15,360 experts. Only the native reference accepts
`--large-oracle` with this check. Supply a trace covering all its routes.
It can use an unnamed temporary file for native weights above 150 GiB
of host storage. The report lists these bytes separately from the native
pack's expert hole. The packed runs keep all weights resident.

For new kernels, `longctx.py sample --archive row` reads eight native and FMX1 ranges
into tmpfs. Build [the unpacking probe](README.md#small-kernel-checks) and
`cmake --build build --target fmx1-parity`. Use the unpacking probe with
`/dev/shm/fmxbench-row/replay.bin /dev/shm/fmxbench-row/fmx --check` for
paired bytes and guards. Use `--compact` for CPU1. Run `fmx1-parity /dev/shm/fmxbench-row` for fused
products against native GPU and CPU results. Prefix each command with
`compute-sanitizer --tool memcheck --leak-check full` and separately
`compute-sanitizer --tool synccheck`. Use `--bench` on the product
probe for isolated CUDA timings without the sanitizer.

With a diagnostic binary use `--profile --plan edit.json` and
`longctx_report.py --layers layers.csv PROFILE`
to reduce the trace. The report groups verification passes by their actual
width, including two and three rows. The profiler times the original streams with
CUDA events and collects them after each pass. Its per-layer clocks include
launch gaps. Host collection and GPU work can overlap. Sum only exposed
intervals on the compute stream. The prefill breakdown intersects those
waits with the staging stream. Per-layer means use the observed count for
that layer because early chunks can stop at the last KV source. Layer −1
is the output head. Keep raw profiles, route IDs, plans and responses private.
