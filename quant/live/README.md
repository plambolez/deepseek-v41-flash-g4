# Replaying the G4 diagnosis

The fast path for future CPU work uses the private sample. The complete
server experiment needs a disposable development guest. See the [outcome](../README.md)
before paying to repeat either. No serving behavior changes in this checkout.

## Small CPU test

The 225,853,584-byte `traces/replay.bin` contains 12 native experts with
one public route input each. [sample.py](sample.py) selects from the
counting trace across layers 0–39. Keep the sample, prompt outputs, raw
profiles, route IDs and activation dumps outside Git. The original SHA-256
is `2378b57e22b1a753943595cb3247c8f9dbe684c58ef202e7ffee13d5ab7640c1`.
The saved capture has its own `SHA256SUMS`. Use [the portable checks](../check)
to verify it and reproduce the aggregates without a GPU or cloud access.

Run the following on an AVX-512 x86-64 Linux CPU with VNNI, VBMI2 and
F16C. Use GCC 13 or a compatible C++20 compiler and OpenMP. Compile
on the target machine. Supply `CAPTURE` as the private result directory.
Choose thread counts no larger than the allowed CPU set on smaller VMs.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
g++ -O3 -march=native -std=c++20 -fopenmp -Ibasalt/include \
    quant/live/replay.cpp basalt/src/kernels/cpu/mxfp4_avx512.cpp -o "$work/replay"
lscpu -e=CPU,SOCKET,CORE,NODE
OMP_PROC_BIND=close OMP_PLACES="$(seq 0 47 | sed 's/.*/{&}/' | paste -sd,)" \
    OMP_NUM_THREADS=24 "$work/replay" "$CAPTURE/traces/replay.bin" \
    quant/results/contexts.txt 1 4 8 16 24 48 | tee "$work/replay.jsonl"
```

The G4 exposed one NUMA node with L3 groups of eight cores. The first
24 CPUs were distinct cores and siblings were numbered 24 higher. Adjust
`OMP_PLACES` to the actual machine. The replay rotates seven kernels in
both orders with one warmup and ten timed repetitions. Inputs and outputs
fit in a small VM. The capture has actual FP32 inputs. The replay makes
fixed Q8 operands with plain SwiGLU and uses Basalt's native gate/up and
down kernels. It compares all resulting rows bit for bit with the native
path. It times the kernels independently of routing and the engine's queue.

| G4 threads | Native dot ms | Copy then dot ms | Exponents only ms | Restore only ms | Restore and dot ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 15.44 | 16.41 | 4.17 | 237.24 | 246.55 |
| 8 | 4.07 | 4.03 | 0.54 | 29.68 | 30.96 |
| 24 | 1.20 | 1.18 | 0.19 | 10.14 | 10.53 |
| 48 | 1.17 | 1.14 | 0.18 | 7.03 | 7.35 |

The measured 24-thread restoration cost survives removal of the scheduler,
server and GPU. SMT helps but cannot recover most of this gap.
[measure.py](measure.py) reads all thread counts and the live traces.

## Reproduce the isolated guest

The full experiment requires the original v3 development image, which
is outside this release. Check [Spot quota](../../cloud/README.md#spot-capacity-and-quotas)
before provisioning. The historical guest used driver 580.196.07, CUDA 13.0, GCC 13.3.0 and
an RTX PRO 6000 Blackwell Server Edition. Reserve a fresh, session-owned
`g4-standard-48` with four local NVMe SSDs, an auto-deleted 80 GB boot
disk, a short Spot deletion cap and the storage read-only reader identity.
Leave autostart off. The name pattern for [scratch](../../cloud/scratch)
is `ds41-ttft-` followed by 12 lowercase hex digits. Run that initializer
only on the new blank volumes. It formats them. Supply instance
metadata `ds41-project=$PROJECT` and set the [bucket and generation
pins](../../cloud/README.md#configure-your-project) on the guest.

Copy `quant/`, `cloud/stream.py`, `cloud/ds41_download/`, `cloud/scratch` and `startup/start-serving`
preserving relative paths. Use a fresh guest work directory in user space.
Include a compatible [libcurl reader](../../cloud/ds41_download/README.md)
or build it before staging. The original guest also supports the Python fallback.
These scripts change the private guest's `/opt/basalt` and build a
single-slot instrumented binary. Existing engines and other guest versions
are outside this experiment. [test_overlay.py](test_overlay.py) exercises
the replacements on [v3 source excerpts](v3-patch-sites.txt) in a temporary directory.

```bash
set -euo pipefail
umask 077
here=$PWD
sudo bash cloud/scratch
python3 -uB quant/live/stage.py
cd /opt/basalt
sudo chown -R "$(id -u)" /opt/basalt
cp -n bin/basalt bin/basalt.orig
for patch in overlay workers pool capture diagnose even; do
    python3 -B "$here/quant/live/$patch.py"
done
export PATH=/usr/local/cuda-13.0/bin:$PATH
cmake --build build --target basalt -j 8
sha256sum bin/basalt bin/basalt.orig
cd "$here"
bash quant/live/prepare.sh
python3 -uB quant/live/trial.py control control01 | tee /mnt/ds41/control01.jsonl
bash quant/live/pair.sh oracle01 aligned01 oracle02 diag02 aligned02 even01
```

The script creates `diag01` if absent, then uses its routes to stage the
native RAM control. A CPU expert outside that list aborts the control.
Run each tag once per guest. Use only the three built-in public fixtures
on loopback port 18213. The activation hook records model inputs.
For a fresh experiment keep the exact order, build and clocks with the
logs. This invocation builds all diagnostics up front. The original
exploration added the probes incrementally.

| Tag | What changed |
|---|---|
| `control01` | Frozen native file-backed reference |
| `resident01` and `exact01` | Full expert expansion in lookup, respectively merged zeros and signed zeros retained |
| `workers01` and `exactworkers01` | Decode requested 16-row tiles in the CPU jobs |
| `prepared02` | Read prebuilt signed-zero-preserving archive and sparse GPU companion |
| `diag01` and `diag02` | Instrumented exact worker runs with ordinary row partitions |
| `oracle01` and `oracle02` | Preload only the reference requests' native RAM union |
| `aligned01` and `aligned02` | Align CPU splits to 16 rows and parallelize prefill staging |
| `even01` | Same aligned jobs, distribute their tiles evenly |

The first worker prototype used an opaque handle in a native blob slot.
The native down-row prefetch assumes a real weight address. The later
diagnostic runs and checked-in scripts explicitly guard that path and
require the worker patch with its matching pool changes. Use those runs
for the diagnosis. Historical `prepared01` finished loading but a writable
observation mapping hit an allocation limit before serving. [observe.py](observe.py)
uses read-only mappings. A known-read check with 41 files detected a page
and an access event on each of the two test inputs read.

[prepare.cpp](prepare.cpp) creates a separate sparse part 1, retains the
GPU bytes at their native offsets and links the companion part 2. The
original stays intact. Only use fresh private shards produced here and
validated by [prepare.sh](prepare.sh). The compact reader is an experiment
for these exact bytes, without a general parser for untrusted files.

## Instrumentation and verification

* [trial.py](trial.py) samples Linux MemAvailable, free VRAM and read
  sectors of the scratch array, then saves complete choices, timing records
  and digests. The driver terminates its server process group after the run.
* [diagnose.py](diagnose.py) instruments the single-token path and the
  prefill staging loop. [timing.hpp](timing.hpp) records worker time
  including the driver when it participates. [gpu_times.hpp](gpu_times.hpp)
  uses asynchronous events and queries completed pairs. A trailing pair
  can remain unread. Complete counting intervals exclude that tail.
* `D` rows in `timing.csv` have the layer, CPU count, monotonic nanoseconds
  at entry, around the ID wait, around CPU dispatch, around the join and at
  release. They then report gate/up and down task time, restoration time,
  job count and restored tiles, active threads, longest summed task time
  per thread and CPU mask. `P` has the layer, total and host experts in
  the batch, host timestamps around buffer reuse and restoration.
  `G`, `W`, `H` and `K` use CUDA milliseconds for GPU routed work, the GPU
  join wait, prefill host-to-device copies and prefill expert compute.
* Run `bash quant/live/profile.sh diag02` in a second shell during load
  to sample the selected process during counting. The historical profile
  used Linux perf at 149 Hz for three seconds on `diag02` and `aligned01`.
  Keep the matching executable or its disassembly with the offsets.
  [report.py](report.py) checks the original instruction boundaries,
  which can move on any rebuild.
* Keep the guest files and streamed progress separately from Git. The
  original analysis reads `traces/<tag>/` for choices, routes and timers,
  `traces/<tag>.jsonl` for diagnostic events and top-level event logs for
  the early trials. [sample.py](sample.py) recreates the private replay
  from part 1, the `deepseek41-40x384.prof` file and `public-activations.bin`.
  [calibrate.py](calibrate.py) rotates the capture for the C4N projection
  test. The complete CPU weights never need to leave the temporary guest.
* For Spot runs, verify the number of completed requests, file checksums
  and logs locally before releasing the VM. Follow [cleanup guidance](../../cloud/README.md#spot-capacity-and-quotas)
  or transfer ownership explicitly when another session needs the machine.
