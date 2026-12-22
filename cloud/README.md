# Google Cloud setup for a single G4

## Configure your project

The server runs in `us-central1`. Supply a Google Cloud project with
Compute Engine, a default network, a regional Standard bucket with a flat
namespace and Autoclass off, and a reader service account. Authenticate
`gcloud` as a user who can manage these resources, attach the account,
inspect the bucket, list objects and upload build inputs. The guest uses
its attached identity and needs object read access. The optional importer
uses a separate account with object creation access.

Set these in your controller shell. Replace the sample values and keep
your settings outside Git. `BUCKET` is a bare name. The scripts read
exported variables directly.

```bash
export PROJECT='your-project-id'
export BUCKET='your-regional-bucket'
export READER_SA='your-reader-service-account-email'
export CLOUDSDK_CORE_PROJECT="$PROJECT"
export IMAGE_PREFIX='g4-basalt'
export IMAGE_TAG='fmx-v1'
export OWNER_LABEL='g4-inference'
```

1. Stage the [verified native pair](../MODEL.md#artifact-identity) under
   `gs://$BUCKET/native-1214/`. Use the original filenames. To run the
   [optional importer](#rebuild-or-recover), also export `TRANSFER_SA`
   with its account email and run `cloud/prepare import`. Wait for both
   uploads to finish and verify them before pinning their generations.

   ```bash
   native="gs://$BUCKET/native-1214/DeepSeek-V4.1-Flash-1214"
   DS41_GENERATION_01=$(gcloud storage objects describe "$native-01.basalt" --format='value(generation)')
   DS41_GENERATION_02=$(gcloud storage objects describe "$native-02.basalt" --format='value(generation)')
   export DS41_GENERATION_01 DS41_GENERATION_02
   ```

2. [Publish and verify a row archive](../startup/loader/README.md#publish-on-c4n)
   in the same bucket. Record the full generation-qualified index URI
   in `DS41_FMX_INDEX`. For example, with `prefix` set to the archive's
   `gs://` directory, run

   ```bash
   generation=$(gcloud storage objects describe "$prefix/index.json" --format='value(generation)')
   export DS41_FMX_INDEX="$prefix/index.json#$generation"
   ```

   The [priority row cache](../startup/loader/README.md#prepare-a-priority-archive-offline)
   is optional. Set `DS41_ENGRAM_GENERATION` only for a matching verified
   cache. Otherwise the guest reads the original Engram rows.
3. [Build the image pair](../startup/image/README.md) with the same
   `IMAGE_PREFIX` and `IMAGE_TAG`, then follow the [serving guide](../startup/README.md#serve-on-a-g4).
   The image prefix defaults to `g4-basalt`, the tag to `fmx-1221m` and
   the ownership label to `g4-inference`. Use a new tag for each build.

The controller passes the bucket, pins and expected project in instance
metadata. For commands run manually on a guest, export `BUCKET`,
`DS41_GENERATION_01` and `DS41_GENERATION_02` there too. No key file is
needed. The [published results](../startup/results/README.md) use aliases
for private object generations. Only pins from your own bucket will work.

## Spot capacity and quotas

Check current usage, regional quotas and GPU family quota before launching.
A listed machine type does not guarantee available capacity.

```bash
gcloud compute instances list --format='table(name,zone,machineType,status,labels)'
gcloud compute disks list --format='table(name,zone,sizeGb,status,users)'
gcloud compute regions describe us-central1 --flatten=quotas \
  --format='table(quotas.metric,quotas.usage,quotas.limit)'
gcloud compute project-info describe --flatten=quotas \
  --format='table(quotas.metric,quotas.usage,quotas.limit)'
gcloud quotas info describe CPUS-PER-VM-FAMILY-per-project-region \
  --project="$PROJECT" --service=compute.googleapis.com --format=json
```

Check [Spot quota rules](https://docs.cloud.google.com/compute/resource-usage#preemptible_quotas)
and [current prices](https://cloud.google.com/spot-vms/pricing). A stockout
can be local to one zone. The [controller](../startup/README.md#run-a-cold-start)
can retry other Iowa zones while keeping the data in-region. Use a short
VM lifetime, disposable scratch and an auto-deleted boot disk. After a
failure, verify the project, zone, instance ID, labels and attached disks
before deleting resources. Check both lists again for leftover VMs and disks.

## Storage transfer experiment

For inference use [`startup/serve`](../startup/README.md#serve-on-a-g4).
The `cloud/spot` wrapper below launches the historical storage probe.
For regular downloads see the [shared CLI and library](ds41_download/README.md)
and [CPU and checksum measurements](../startup/results/download.md).

The two native parts occupy 510,747,237,457 bytes, about 475.67 GiB or $9.51 per 730-hour month at
[$0.02/GiB-month](https://cloud.google.com/storage/pricing), before operations,
image storage and VM time. Use the same regional bucket from any Iowa zone.
The experiment used uniform access and enforced public access prevention.
The original pinned public files are recoverable from Hugging Face.
Keep unique user data elsewhere.

The probe runs on a separate v1 development image and reads directly from
the bucket. Its allocations last only for one run. For timing into live
Basalt allocations and the effect on first visible content, see the
[resident loading guide](../startup/loader/diagnosis.md).

## First Spot run

Measured 2026-12-20 on [one Iowa G4](../G4.md#observed-on-the-first-spot-vm)
with the v1 Ubuntu 24.04 image. The client read 160 GiB of expert
data into RAM, the next 80 GiB into VRAM, and the complete 188.83 GiB
Engram section into a new local file. All three paths started together
in combined trials. See [measurements](results/2026-12-20/measurements.json)
and [inventory](results/2026-12-20/inventory.txt), including the exact
script hashes and object aliases. All five [full Engram hashes](results/2026-12-20/checks.txt) matched. These were fresh destination allocations
on one running VM. Repeated reads may benefit from upstream caching.

| Client | Memory only | Engram only | Sequential sum | Together |
|---|---:|---:|---:|---:|
| One Python process, 8 threads/path, 16 MiB requests | 444.0 s | 491.6 s | 935.6 s | 676.7 s |
| 8 processes, 4 threads/path/process, 8 MiB requests | 85.7 s | 152.4 s | 238.1 s | 162.5 s, 161.1 s |

The faster runs reached VRAM at 56.8 and 45.6 seconds and RAM at 101.9
and 78.9 seconds. Both durations are measured from transfer start. All
completion times include the final disk flush where applicable. Setup
added 2.1 seconds to each fast combined run. The separate post-run hash,
VM provisioning, boot, RAID initialization, loader placement and model
initialization are outside these times. No tokens were generated.

The improvement depends on client concurrency. In a separate RAM-only
16 GiB test with 16 MiB requests, keeping eight total threads but spreading
them across four processes cut 27.6–30.2 seconds to 19.2–19.3 seconds.
Eight processes with eight threads each took 4.1 seconds once. The full
comparison changes process count, thread count and buffer size together.
It cannot isolate the effect of any one parameter.

Engram is the last path to finish. At 1,320 MiB/s the 202,758,032,400-byte
section needs 146.5 seconds of writes. Overlapping the memory work added
only 9–10 seconds above the measured disk-only control. Start Engram early
and keep the disk busy when testing the full transfer. The diagnostic
splits VRAM across eight CUDA contexts. It consumes extra memory and
does not provide usable inference state. The original measurements used
Requests' default body assembly. For the historical implementation use
the recorded script hashes. The current reader accepts larger blocks.

To reproduce the faster run, copy `cloud/{stream.py,processes.py,parallel-trial}`
to the same guest directory. After mounting scratch as below, run
`bash parallel-trial`. Allow at least 570 GiB of free scratch. The wrapper
replays the measured command sequence, with full checksums outside timing.
Collect its printed results directory. To reproduce an isolated RAM test use
`python3 processes.py --processes 4 --threads 2 --ram-mib 16384`.
The original [trial](trial) below gives the slower single-process comparison.
Use separate fresh VMs when the two suites could exceed the one-hour cap.

## Run on a fresh Spot VM

Use your own `${IMAGE_PREFIX}-v1` image for this historical test.
Start from the repository root. The following creates a billable test VM,
with a one-hour runtime limit and deletion on termination. An early Spot
interruption can happen at any time. It uses the project default network
and an external address. No API server starts. G4 uses an auto-deleted
Hyperdisk Balanced **boot disk only** because this machine series excludes
Persistent Disk. No model data disk is attached. Four local NVMe devices
are disposable. See [G4 hardware](../G4.md).

```bash
export CLOUDSDK_CORE_PROJECT="$PROJECT" CLOUDSDK_COMPUTE_ZONE=us-central1-b
cloud/spot "$CLOUDSDK_COMPUTE_ZONE"
gcloud compute scp cloud/{stream.py,scratch} ds41-test:~/
gcloud compute ssh ds41-test
```

On the guest, export the [bucket and native pins](#configure-your-project)
and check the device inventory first. The scratch script creates
RAID 0 and a fresh ext4 filesystem **only** on four signature-free 375 GiB
local disks on the named VM. Inspect any mismatch and stop if a device
identity is unclear. Never force it against existing volumes.

```bash
nvidia-smi
nvcc --version
/opt/basalt/bin/basalt --version
lsblk -o NAME,MODEL,SIZE,TYPE,MOUNTPOINTS
ls -l /dev/disk/by-id/google-local-nvme-ssd-*
sudo bash scratch
python3 stream.py --ram-mib 256 --gpu-mib 256 --engram-mib 256 --output /mnt/ds41/smoke
```

For the automatic trial copy `cloud/trial` alongside the other scripts
and run `bash trial` after the scratch mount. It creates a fresh results
directory under the guest home and prints its path. Copy that entire
directory locally before deleting the instance. The trial includes
inventory, a worker-count sweep, full transfers and Engram checksums.
The following commands describe the equivalent manual test.

For the first paired measurement use the same chunk size, worker count and
section ranges. The shared run targets 160 GiB of RAM, 80 GiB of VRAM and
the entire 188.83 GiB Engram section, with a different output file for each
disk pass. All sizes are adjustable. Check free memory first.

```bash
set -eo pipefail
python3 stream.py --ram-mib 163840 --gpu-mib 81920 | tee memory.json
python3 stream.py --engram-mib -1 --output /mnt/ds41/table-alone | tee disk.json
python3 stream.py --ram-mib 163840 --gpu-mib 81920 --engram-mib -1 \
  --output /mnt/ds41/table-together | tee together.json
sha256sum /mnt/ds41/table-{alone,together}
```

The expected SHA-256 for each complete Engram file is
`add93bda4b96a9453587ae7bd55b3db07786447585d488779546fb4095803d54`.
Hash after timing. RAM and VRAM use disjoint expert ranges. The probe checks
the pack identity, generation, Content-Range and size of each response,
then samples the first 4 KiB of each destination. It uses HTTPS, Python
buffers, synchronous CUDA copies per worker and buffered writes with a final
fsync. This provides a baseline for testing a later native loader.
For interpretation, compare the simultaneous run with the slower of the
two independent runs. Check RAM and VRAM completion separately from fsync.
Try `--workers 4`, `8`, `16` per destination and `--chunk-mib 8`, `16`, `32`
on smaller samples before repeating full runs. Watch CPU, memory and disk
traffic. Use fresh filenames. A failed transfer can leave a partial file.

Retrieve results from the Mac before the VM expires, then release it.

```bash
gcloud compute scp ds41-test:~/memory.json ds41-test:~/disk.json ds41-test:~/together.json /tmp/
gcloud compute instances delete ds41-test
```

## Rebuild or recover

[prepare](prepare) creates billable resources with fixed VM names.
Use `TRANSFER_SA` for imports and `READER_SA` for builds. The `build` and
`image` commands below describe a historical v1 probe. They require a
separate, digest-matched source archive that is absent from this release.
Use [the current image builder](../startup/image/README.md) for serving.

* `cloud/prepare import` uses [import.sh](import.sh) and [relay.py](relay.py)
  to transfer both public parts concurrently on a CPU VM. Each part uses eight
  concurrent source range reads and a bounded in-memory upload. The relay
  hashes in order and withholds the final chunk until SHA-256 matches. A new
  process starts a fresh upload. Existing objects will not be overwritten.
  To recover a single part on an importer with Python requests, run
  `python3 relay.py 02` or `python3 relay.py 01 --file PATH` for a local
  source. For authenticated downloads use `--auth-stdin` and protected stdin.
  Never put credentials into startup metadata. Remove the temporary creator
  grant after verifying both objects. The initial import used a temporary
  disk for part 1 and the streaming path for part 2. Subsequent imports
  avoid the disk. The CLI's destination checks require additional permissions,
  so this workflow uses the resumable API.
* `cloud/prepare build` uses [build.sh](build.sh) with an archived Basalt
  source snapshot at `build/ds41-source-v1.tar.gz` in the same bucket.
  It is pinned by digest because the original workspace lacked upstream
  history. The VM installs Ubuntu GCP open NVIDIA modules and CUDA 13.0,
  then compiles only DeepSeek 4.1 for SM120. Packages follow repository
  updates. See `/opt/ds41-packages.tsv` for the installed versions.
* Record the disk ID with `gcloud compute disks describe ds41-build-v1`
  and watch serial output for `DS41 BUILD COMPLETE`. Use `cloud/prepare image`
  if still running or `cloud/prepare image VERIFIED_DISK_ID` after shutdown.
  Retire the temporary builder after
  verifying the image. Keep distinct version names when iterating.
* Run offline probe tests with `python3 -B -m unittest cloud.test_stream cloud.test_relay`
  with requests installed. These require neither GCP credentials nor CUDA.
