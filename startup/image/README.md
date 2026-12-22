# Build a matched development and production pair

[Configure the controller](../../cloud/README.md#configure-your-project)
with your own `PROJECT`, `BUCKET`, `READER_SA` and `IMAGE_PREFIX`. Choose
an unused `IMAGE_TAG` and keep it for both invocations and the
[serving launch](../README.md#serve-on-a-g4). The public repository
contains no pre-built images. These commands create billable CPU
builders and persistent Compute Engine images in Iowa.

```bash
python3 -B -m unittest startup.image.test_pair
export IMAGE_TAG=fmx-v1
startup/image/pair dev "$IMAGE_TAG" --fmx
startup/image/pair prod "$IMAGE_TAG" --fmx
```

The [builder](pair) packages the working contents of Git-tracked Basalt
files, including staged additions, and the explicit guest scripts. Check the
diff and stage new engine files before running. The source archive uses
normalized ownership, modes and timestamps. Its SHA-256 selects the private
bucket object and is checked before extraction. No personal credentials are
needed inside the images. The reader service account has bucket read access.

* `${IMAGE_PREFIX}-dev-<tag>` uses the pinned Ubuntu GCP base and
  [CUDA toolchain](../../cloud/build.sh). It compiles the single-GPU SM120
  DeepSeek 4.1 engine and the [shared libcurl reader](../../cloud/ds41_download/README.md).
  Both image roles check that the serving account can load the library and
  run `/opt/ds41/download`. The optional gRPC SDK is a separate build.
* `${IMAGE_PREFIX}-prod-<tag>` boots a copy of that dev image and
  [removes](prod) the extra build packages, source and compiler output
  outside the runtime. It does not recompile Basalt. The [capture checks](finalize)
  verify the dev runtime file hashes and check imports and executable access
  under the unprivileged serving account.
* Each image records its role in `/opt/ds41-image`, source digest in
  `/opt/ds41/source.sha256`, retained runtime hashes in
  `/opt/ds41-runtime.sha256` and package versions in `/opt/ds41-packages.tsv`.
  Repository packages can change between independently built pairs.

Capture requires the guest completion marker and a stopped builder. On
success the temporary VM and boot disk are deleted. On failure inspect
`ds41-bake-<role>-<tag>` in `us-central1-b` and remove it after diagnosis.
The two-hour runtime cap stops the CPU VM, leaving its disk billable.
[check-image.sh](../../cloud/check-image.sh) is a CPU-only smoke script for
fresh boots. Paired images use the bundled probe. For a legacy v1 image,
include `ds41-stream=cloud/stream.py` with `--metadata-from-file` when
launching the smoke test. CUDA execution requires a live G4.

## Guest contract

The [systemd unit](ds41.service) starts the [boot script](boot) after
network availability. Metadata `ds41-autostart=1` explicitly enables a
serving launch. The scratch guard checks `ds41-project` metadata against
the actual project ID and requires the expected VM name and four blank
local disks. The controller's `ds41-ttft-` plus 12
lowercase hex digits works on both old and new images. New images also
accept `ds41-<purpose>-<12 lowercase hex digits>` for explicit serving
boots, where the purpose is lowercase alphanumeric starting with a letter.
Manual scratch probes still require the controller pattern or `ds41-test`.
CPU builds and ordinary development boots leave scratch untouched.
The v1 benchmark uses the same script
through GCE startup metadata with the scratch, serving and stream helpers
injected. Paired images already contain them.

The boot script runs NVIDIA initialization and scratch setup concurrently.
It drops privileges to `ds41` for `/opt/ds41/start-serving` in
`/opt/basalt`, with home under `/mnt/ds41/home`. Guest marks in
`/var/log/ds41/events.jsonl` carry the event, uptime in seconds and UTC Unix
milliseconds. Read `/var/log/ds41-serve.log` with sudo for diagnostics.

## FMX1 images

Pass `--fmx` to **both** invocations of `pair` with the same unused tag.
The image families have a separate `-fmx` suffix. The dev bundle copies
tracked [Basalt sources](../../basalt/src/fmx/) unchanged. Both build
scripts enable `BASALT_FMX1` when the bundle carries the FMX1 image
marker. Streaming uses the same downloader headers as the guest. The
FMX1 host kernels target Zen 4 instructions because the CPU builder
differs from the G4 host. Production keeps the exact binary and its
OpenMP and libcurl runtime.

For edits to files in an existing FMX1 build, use
`startup/image/pair dev NEW --fmx --from-dev OLD`, then
`startup/image/pair prod NEW --fmx`. The [rebuild](rebuild) checks the base
runtime and both source digests, replaces only changed files and reruns
CMake, Ninja, the downloader build and the same capture checks. Use a clean
dev build when the file set or toolchain changes.

The image contains the loader and engine. The controller supplies
`DS41_FMX_INDEX` as `ds41-fmx-index=gs://BUCKET/PREFIX/index.json#GENERATION`
in instance metadata. It also supplies the native bucket and both
generation pins. Keep the matching index URI with each release. For
rollback, set `ROLLBACK_TAG` to an existing compatible tag before
launching. The image family advances at capture. Normal launches use
the exact image name.
On the row archive `ds41-fmx-plain=1` skips DSpark.
The controller sets `ds41-optional-gets` for the metered build. Missing metadata
disables optional traffic. Use the paired engine and supervisor together
because the expert completion message now includes request counts.
`ds41-fmx-swap=0` disables the index stride. Only a public-fixture verification
run should set `ds41-fmx-verify=1`. This enables private route tracing and
allows the controller to restart the server as a trace-specific native control.
See [the loader](../loader/README.md#integrating-the-next-archive) and
[the benchmark](../README.md#run-a-cold-start).

The FMX1 image also installs a read-only early boot service. At capture,
[fmx-image](fmx-image) lists Python dependencies, the engine and its
serving modules. The unprivileged service reads only that list on an
NVIDIA guest while systemd starts networking. It has no model or network
dependency. The regular boot still checks autostart, scratch and GPU
readiness. The controller collects read-ahead marks in `hardware.log`
and launcher import time in the guest's `fmx_start` event.

On the FMX1 image the launcher starts under `ds41` with its video group
while the root setup runs. The pipe releases it only when the GPU and
stripe are ready. Package and interpreter checks run at capture. The
supervisor invokes the same `serve.server` module as `basalt serve`
with the explicit engine path. Model, listener, engine and GPU initialization
still have to succeed before the controller accepts the guest.
