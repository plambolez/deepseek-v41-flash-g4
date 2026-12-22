# Compare storage clients and download order

Use these probes on Linux with the model reader service account.
`bench.py` reads pinned 1214 expert or Engram data into shared memory.
`pressure.py` adds [bounded writes to NVMe](#measure-memory-pressure-and-actual-nvme-writes).
Both run independently of CUDA, the engine socket and inference.
See the [transfer results](../../results/transport.md) and the separate
[engine measurements](../../results/resident.md).

## Build once

The CPU builder and test guest can be different machines. Use compatible
Linux x86-64 systems and check `ldd` on the guest. Keep the two executables
and [bench.py](bench.py) from the same revision. The development image
doesn't need the SDK or a new Basalt binary.

On Ubuntu 24.04 with GCC 13, libcurl development files, Python 3 and
Requests, run the following from this directory. The gRPC target
uses Bazel 9.3.0 and the [Google Cloud C++ storage plugin](https://docs.cloud.google.com/storage/docs/enable-grpc-api).
The CPU builder had git, zip, unzip, pkg-config and development files for
Python, OpenSSL and zlib. Use C++17 for this standalone build. GCC 13 rejected
a gRPC telemetry destructor in C++20 mode.

```bash
cd ../../../cloud/ds41_download
c++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread probe.cpp -lcurl -o ../../startup/loader/native/curl_reader
bazel build -c opt --jobs=14 --cxxopt=-std=c++17 --host_cxxopt=-std=c++17 //:grpc_reader
strip -o ../../startup/loader/native/grpc_reader bazel-bin/grpc_reader
cd ../../startup/loader/native
python3 -B -m unittest -q test_bench
```

The offline tests work on the Mac too. They compile a local libcurl reader
when `curl-config` is available. The [startup suite](../../check) includes
them. Keep binaries and private logs outside Git.

## Run on a quiet guest

Copy the trusted executables, `bench.py`, [priority.json](priority.json)
and [stream.py](../../../cloud/stream.py) into a private directory on
the guest. Include [pressure.py](pressure.py) for the disk trial. Each
case makes billable reads. Run in that directory.

```bash
python3 -B bench.py --mib 32 --grpc ./grpc_reader \
  --sha256 3e13e071179fc0c5713a3aad348f1d382ad84e71a991faff9fd5f8806624bd33 \
  python:4:8:file curl-dir:4:8:file grpc:4:8:file

python3 -B bench.py --plan priority.json --grpc ./grpc_reader \
  python:16:8:file curl:16:8:file curl-dir:16:8:file grpc:16:8:file \
  curl-dir:16:8:first curl-dir:16:32:first curl-dir:16:8:file python:16:8:file
```

Cases specify client, workers, maximum MiB per range and order. The
Python control uses the guest's Requests reader with up to four threads
per process and 8 MiB body blocks. Each libcurl worker has its own reusable
HTTP/1.1 handle. The gRPC workers share one SDK client. The SDK uses the
VM identity. Check the actual data peers before claiming
[direct connectivity](https://docs.cloud.google.com/storage/docs/direct-connectivity).
The protocol alone doesn't establish the route.
During a separate read, sample `ss -Htinp` on the guest. Restrict results
to `grpc_reader` and compare the peers with large `bytes_received` counters
against the documented address ranges. A control connection on port 443
can coexist with direct data sockets.

`python-dir` and `curl-dir` select Ubuntu's hashed system certificate
directory at `/etc/ssl/certs`. Both verify the server. In the libcurl
variant [CAPATH](https://curl.se/libcurl/c/CURLOPT_CAPATH.html) supplies the
trusted issuers and replaces the separate [CA bundle](https://curl.se/libcurl/c/CURLOPT_CAINFO.html).
Compare the first connections and repeated reads separately.

## Change the layout without changing the client

The example selects four 128 MiB priority intervals in a 2 GiB sample.
Replace it with sorted, nonoverlapping spans of varying byte lengths.
`offset` is relative to the selected section. Gaps are skipped. Adjacent spans
with the same `first` flag merge up to the request limit. `file` issues
jobs by offset and `first` issues all marked jobs first. Background reads
can overlap priority reads still in flight. Both orders write the same
packed destination in file order. No expert size, quant, routing profile
or GPU placement is implied. A repack needs its own pinned object and
section adapter before replaying its actual plan.
Use `--first-mib` with a plan to change the request cap for priority
spans independently of the background cap in each case.

To replay the large G4 comparison, scale the example to 96 GiB and
select a slice beginning at either 0 or 144 GiB. Keep the same tmpfs
page policy for both commands. Here `$ram` is the path to a private
tmpfs with room for at least 96 GiB. Compare the block digests across
the two commands or pass the first digest via `--block-sha256`.

```bash
python3 -B - <<'PY' > large.json
import json
start_gib = 0
with open("priority.json") as f:
    spans = json.load(f)
for span in spans:
    span["offset"] = (start_gib << 30) + 48 * span["offset"]
    span["bytes"] *= 48
print(json.dumps(spans))
PY
python3 -B bench.py --tmpfs "$ram" --blocks --plan large.json --grpc ./grpc_reader \
  grpc:96:128:file grpc:96:128:first
python3 -B bench.py --tmpfs "$ram" --blocks --plan large.json --grpc ./grpc_reader \
  --first-mib 8 grpc:96:128:first
```

The harness checks the full sample after timing. Supply `--sha256`
or use the first case as a reference. For large samples `--blocks`
checks in parallel and reports `block_sha256`, the SHA-256 of concatenated
binary SHA-256 digests of consecutive 16 MiB blocks, including the short
tail. Replay that reference with `--block-sha256`. A mismatch stops the comparison.
Repeat controls, change the slice and reverse order before picking a winner.
Use enough ranges to keep all workers busy for several rounds.

* `required_s` ends at the last completed priority range. `total_s` ends at
  the last completed range. Both start at reader initialization, after
  common metadata and planning. Neither proves the model can run.
  `required_p99_bytes_s` and `p99_bytes_s` stop at 99% of the respective
  bytes in fully completed ranges. Compare those with the last completion
  to see whether a slow request sets the end time.
* `wall_s` includes process launch and teardown. `cpu_s` sums child CPU.
  `system_s` is the kernel portion. `minor_faults` includes destination
  faults and the clients' other allocations.
  `active` is summed request duration divided by `total_s`. The request
  count is logical, so SDK retries may add traffic.
* Timing arrays use p50, p95 and maximum in milliseconds. `header_ms`
  includes connection setup for HTTP. `tls_ms` measures libcurl's TLS
  phase on new connections. Native payload timing ends when application
  code sees data, which can include SDK buffering.

## Check the destination before tuning the network

The default Linux destination is a new `memfd` for each case. With many
threads taking their first write fault on a single shared mapping, kernel
CPU can dominate. To compare [Linux page policies](https://docs.kernel.org/admin-guide/mm/transhuge.html#huge-pages-in-tmpfs-shmem)
use `--tmpfs DIR` on an existing private tmpfs with enough free space.
Confirm the policy with `findmnt -T DIR` and sample `ShmemHugePages`,
`Shmem`, `AnonPages` and `MemAvailable` from `/proc/meminfo` during the
transfer. A mount option is a request. Count the backing actually obtained.

On a disposable Ubuntu guest the following example confines a temporary
mount to one process tree and drops privileges before running the probe.
Run as the login user in the private probe directory. Use an otherwise
identical `huge=never` mount for the control. No global setting changes.

```bash
ram=$(mktemp -d)
sudo unshare --mount --propagation private -- /bin/sh -eu -c '
  mount -t tmpfs -o size=32G,huge=always,mode=0700,uid="$1",gid="$2",nosuid,nodev,noexec tmpfs "$3"
  exec setpriv --reuid="$1" --regid="$2" --clear-groups --no-new-privs --reset-env \
    python3 -B bench.py --tmpfs "$3" --grpc ./grpc_reader --blocks --offset-mib 32768 --mib 24576 \
      curl-dir:96:8:file grpc:96:8:file python:96:8:file
' sh "$(id -u)" "$(id -g)" "$ram"
rmdir "$ram"
```

In the service measure the actual anonymous and pinned allocations.
Basalt's [host allocator](../../../basalt/src/core/ram_load.cpp) already
has conditional huge-page advice. A shared file experiment alone cannot
predict the gain for a specific expert allocation.

## Separate Engram bulk reads from misses

Use the second object for both. Compare large sequential reads and a
batch of scattered pages independently. The foreground Python control
uses the guest's single pool of 32 threads. These are fresh clients
for every case. The real pool can reuse connections across batches.

```bash
python3 -B bench.py --section engram --mib 8192 --blocks --grpc ./grpc_reader \
  python:32:8:file curl-dir:32:128:file grpc:32:128:file
python3 -B bench.py --section engram --pages 256 --python-threads 32 --grpc ./grpc_reader \
  python:32:8:file curl-dir:32:8:file grpc:32:8:file
```

`--pages` selects distinct, evenly spaced 4 KiB pages aligned in the
original object. Each page stays one request regardless of the chunk cap.
For prompt replay use `--plan` with the actual deduplicated and clipped
page intervals for a layer. Measure the last required completion. The
background transfer into RAM omits NVMe writes, flushes and handoff.

## Measure memory pressure and actual NVMe writes

[pressure.py](pressure.py) is an optional Linux trial for an idle G4.
Use a private directory on the guest's **already mounted** NVMe array
and a tmpfs with room for the resident sample. For the defaults, use
`size=144G` in the isolated mount example above. Place the following
command after `setpriv`, with `$ram` replaced by the private mount path
and `$scratch` by the separate, writable NVMe directory.

```bash
python3 -B pressure.py --tmpfs "$ram" --scratch "$scratch" --full
```

The default workload holds 136 GiB of expert data plus 20 GiB of other
committed memory. It uses gRPC for the expert sample. A libcurl writer
uses one aligned 16 MiB slot per worker to download and write the same
24 GiB Engram prefix twice. The first file uses buffered writes and the
second uses `O_DIRECT`. Both files are temporary and unlinked. Each trial
includes preallocation, writing, final length correction and `fsync`.
Readback uses direct reads and checks every byte outside the timed interval.
`--full` also transfers the complete table once with direct writes and
checks the pack's section digest. The final check rereads the resident
allocation. No existing model file is modified.

The reserve simulates occupancy. It has no GPU pinning, layer routing,
or prefill workspace behavior. Linux memory counters are host-wide
samples at 100 ms intervals. The slot budget excludes transport internals.
The scratch writer is an experimental sink. Serving would also require
publishing completed ranges safely to foreground page readers.
