# Shared model downloader

The [guest launcher](../../startup/start-serving), [resident service](../../startup/loader/sidecar.py),
[quant preparation](../../quant/fetch.py), [transfer probes](../stream.py)
and [CLI](../download) use the same pinned byte reader.
The [measurements](../../startup/results/download.md) include CPU costs and the
limits of extrapolating from a CPU VM.

## Use it

On an Ubuntu devbox with Python 3, Requests, g++ and libcurl development
headers, run the build once from the repository root. The [image builder](../../startup/image/README.md)
already does this. A compatible prebuilt library can also be placed beside
`source.py`. Use a private, trusted directory outside Git for downloads.
For the native pair, sections or layers, export the [bucket and generation
pins](../README.md#configure-your-project) in the guest shell.

```bash
cloud/ds41_download/build
cloud/download --section experts.layout /tmp/layout
cloud/download --section engram /mnt/ds41/engram --direct
cloud/download --pair /mnt/ds41/reference --direct
cloud/download gs://BUCKET/OBJECT /mnt/quant/sample --mapped --offset 1048576 --bytes 268435456 --first 67108864:8388608
python3 -B quant/fetch.py /mnt/quant/layers --layers 0 1
```

These are independent examples. The full pair consumes 475.67 GiB.
The native pair, section and layer tools check the VM is in us-central1
and the objects are Standard before fetching payloads. The same guard
applies to direct `gs://` downloads from the project bucket. General
external URIs remain the caller's responsibility.
For the layer script copy `cloud/stream.py`, `cloud/1214-experts.json` and
the `cloud/ds41_download` directory with `quant/fetch.py`. Automatic NUMA
placement stripes layer ownership across visible nodes. The CLI takes
byte offsets relative to the source and priority spans relative to the output.
For general URIs, GCE uses the attached reader account. Use `--adc` with
google-auth elsewhere. A final HTTPS URL must support exact byte ranges and a
strong ETag. Redirects are rejected. Keep signed URLs out of commands and logs.

By default, auto selects native libcurl if installed and otherwise uses
Requests. Select `--backend curl` to require native code or set
`DS41_DOWNLOAD_BACKEND=curl` for the whole guest. Optional GCS gRPC uses
the SDK's own application default credentials. Build it on a CPU machine
with `cloud/ds41_download/build grpc --jobs=14` using the
[standalone probe prerequisites](../../startup/loader/native/README.md).
Transfer the resulting `libds41_grpc.so` to a compatible system.
Use `--backend grpc` explicitly. Keep the system CA store available.

## Integrity and restart

Normal downloads check generation or If-Match, exact response bounds and
byte counts. Native model reads also check the pinned pair and section
directory. **No payload digest runs in the default path.** A same-size
corruption can pass. Use trusted immutable sources. To check now or later,
run one of these alternatives.

```bash
python3 -B quant/fetch.py /mnt/quant/layers --verify
python3 -B quant/fetch.py /mnt/quant/layers --verify-only --layers 0 1
cloud/download --section experts /mnt/quant/experts --mapped --verify
cloud/download --section experts /mnt/quant/experts --verify-only
cloud/download --section engram /mnt/ds41/engram --verify-only
cloud/download --pair /mnt/ds41/reference --verify-only
cloud/download --verify-only /tmp/output --sha256 "$expected"
cloud/download --certify /tmp/output /tmp/blocks.json --sha256 "$expected"
cloud/download --verify-only /tmp/output --manifest /tmp/blocks.json
```

`--verify-only` reads local files with no network or credentials. Verify a
live or cached download with `--verify` for native data, or supply an expected
`--sha256` or trusted `--manifest`. A full canonical SHA-256 is sequential.
The [1214 reference](../1214-experts.json) allows parallel per-layer checks.
It was generated from a complete, canonically verified section using
`quant/fetch.py DIR --write-manifest NEW_FILE`. Generate the reference once,
protect it and distribute it with the matching artifact. The block list
itself must be trusted. Generic block manifests use the same schema.
Use `--serial` on all layers to recompute the canonical digest independently.

A CLI transfer publishes by hard link on a local filesystem after the final
flush and requested checks. Repeating the same command can reuse completed
ranges in `.part` and `.part.ranges`. After a controlled interruption the
journal records a file identity checkpoint. A changed or missing checkpoint
discards unchecked ranges. Canonical verification can also resume
individually rechecked ranges after a crash. A small `.NAME.ds41` receipt
binds a completed unchecked file to its source, selection and local metadata.
Unknown outputs are never overwritten. Use a fresh destination to change a
partial download's source or verification policy. `--no-resume` uses private
temporary files and refuses existing output. Quant preparation resumes at
complete layer boundaries and matches the pack identity and layer size.
Live serving uses a fresh directory, a sparse marker and its own readiness
protocol. Never use a partial pack as a complete local model.

## Reuse the transport

```python
from cloud.ds41_download import Client, Range, Source, transfer

client = Client(Source.open(uri), "curl")
spans = [Range(source_offset, byte_count, destination_offset, first=True)]
report = transfer(client, spans, buffer=writable_allocation)
```

Supply a pre-sized `fd` instead for files. The planner preserves holes and
rejects destination overlap. Source offsets, lengths, placement and priority
are independent. Priority controls issue order. Use the coordinator's
`complete(job, result)` callback to record which ranges have actually landed.
A GPU destination still needs completion of its device copy before use.
Worker callbacks must release borrowed views. In C++17 include
[transport.hpp](transport.hpp), link libcurl and keep one
`ds41::download::Reader` per thread. `read_into(reader, offset, dst, bytes)`
performs one exact read into writable host memory. Publish only after success.
The Python client handles retries, credential refresh and scheduling.

For mapped RAM the default cap is twice available CPUs up to 256, with
64 MiB libcurl or 128 MiB gRPC jobs and 8 MiB priority jobs. A bounded disk
writer uses up to 24 reusable 16 MiB slots, reducing concurrency when free
memory or descriptor limits require it. `--direct` uses a separate Linux
O_DIRECT descriptor for whole aligned pages and buffered writes for boundary
fragments. `--mapped` needs space for the whole result. `--workers`,
`--chunk-mib`, `--first-mib` and `--budget-mib` adjust these choices.
The budget estimates transient storage. It excludes the destination and
other processes. Check actual process and host peaks before filling RAM.
