# Preparing native MXFP4 experts for one G4

[Row-aligned G4 results](wave3.md) · [Direct FMX1 results](phase2.md) · [Engine and controls](engine.md) · [PCIe probe](transfer.md) · [Previous CPU study](../cpu.md)

The FMX1 archive covers the 15,360 routed experts of the pinned [1214 pack](../../MODEL.md).
It keeps one home for each expert. [Basalt](../../basalt/src/fmx/) now
builds the optional tier directly for local shards or a [streaming
development guest](engine.md#streaming-on-2016d). Native packs keep their
original format and remain the default.
Non-expert weights, tokenizer, Engram and the optional drafter or image encoder
still come from the original pair.

## Representations

* **Compact CPU** keeps all four-bit codes. [host.hpp](../../basalt/src/fmx/host.hpp) puts four native blocks
  in each 64-byte line in the order used by the AVX-512 kernel. One exponent bit selects
  120 or 121. A per-tile list repairs every exception. [host_dot.hpp](../../basalt/src/fmx/host_dot.hpp)
  prepares Q8 operands once per row task and shares each unpack across up to eight
  inputs. The integer bias and its correction cancel before conversion to float.
* **Dense CPU** spends a second flag on blocks with a restricted set of magnitudes.
  [host_dense.hpp](../../basalt/src/fmx/host_dense.hpp) stores eight base-six digits in 21 bits or eight
  base-seven digits in 23 bits plus their signs. Other blocks keep their codes.
  Each group covers 16 rows. The compressed and literal streams are separate.
  Use this only where the saved memory pays for the slower dot.
* **GPU** uses 32 independent rANS states per group. The encoder in [gpu.hpp](../../basalt/src/fmx/gpu.hpp)
  visits blocks backwards. The [CUDA decoder](../../basalt/src/fmx/device.cu) advances one warp in forward
  order. At width two each symbol is a native weight byte. At width four each symbol
  selects four magnitude pairs and another literal byte gives signs and within-pair
  indices. After a warp ballot, the prefix population count locates each refill.
  The original buffered variants use three shared-memory pages. The paired
  fast path keeps two pages in shared memory and prefetches one into registers.
  For uniform groups a second launch patches exceptional scales before
  prefill MMQ consumes the weights. The [fused decode path](../../basalt/src/fmx/fused.cu)
  applies scale exceptions in shared memory and computes the products directly.
* **Row-aligned GPU** uses length tag 160, width 2 and ten table bits.
  One warp owns a gate/up row or two 72-block down rows. The
  [encoder](../../basalt/src/fmx/row_codec.hpp) stores two literal bytes
  per lane in the terminal state and packs the high bits of the initial
  states. The [shared decoder](../../basalt/src/fmx/row_decode.cuh)
  applies scale exceptions in the same pass for both prefill and decode.
* **Cold RAM** uses exactly the GPU encoding in a CPU file. The engine registers the
  compressed region or copies through a small pinned buffer. [engine.cpp](../../basalt/src/fmx/engine.cpp)
  can overlap uploads with both CPU arithmetic and GPU-resident restoration, and
  optionally retain a reused upload by swapping the two stored payloads.

By default the archive preserves both signs of zero. With `FASTMX_MERGE_ZERO=1`
the paired encoder changes only code 8 to code 0 on the GPU and cold RAM tiers.
This preserves numerical values and changes the underlying bits. Normalized
row archives keep an [offline inverse](zero_signs.hpp). The packer compares
decoded codes with the normalized reference, reapplies the signs and checks
every original byte before publishing a completion marker. A GPU expert
and a CPU expert can still round activations differently. Compare native inference
using exactly the same placement, prefill policy and verification windows.

## Make the archive

Start with the [cloud checks](../../cloud/README.md#spot-capacity-and-quotas). On a CPU guest use the setup in
[CPU preparation](../cpu.md) and keep the sources on the boot disk. Allow enough
room for the input and **one** output plus working memory. On the observed C4N
the 540 GiB tmpfs accommodates the 268.95 GiB input and a single ~250 GiB result.
Keep private inputs and artifacts outside Git. Run in Bash from the checkout.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
model=/mnt/quant/model
out=/mnt/quant/archive
profile=basalt/data/profiles/deepseek41-40x384.prof
bash cloud/ds41_download/build
python3 -uB quant/fetch.py "$model" --numa --backend curl --verify
export OMP_NUM_THREADS=192 OMP_PROC_BIND=spread OMP_PLACES=threads OMP_WAIT_POLICY=PASSIVE
for tool in pack catalog sweep; do
    g++ -std=c++20 -O3 -march=native -fopenmp "quant/fast/$tool.cpp" -o "$work/$tool"
done
"$work/pack" "$model" "$out" "$profile" 131 2 1024 10
```

The positional arguments following the profile are GPU experts per layer, weights
per entropy symbol, blocks per group and log2 table entries. An optional final layer
count produces a partial pilot without a completion marker when less than 40.
A pilot trains on fewer weights. Its table and bytes can differ from a full run.
Use a fresh destination every time. On a G4 the model argument can also be the
staged native part 1. Use 40 pack workers and omit the C4N affinity settings.

For the signed-zero variant set `FASTMX_MERGE_ZERO=1` on the pack command.
For the [Iowa row split](wave3.md#archive), use the [publication recipe](../../startup/loader/README.md#publish-on-c4n)
with an explicit placement map and a fresh pack of both tiers.
For repeated experiments on the **same filesystem and verified input**, set
`FASTMX_REUSE_HOST` to an existing compact archive with the same placement to
link its CPU files, or `FASTMX_REUSE_GPU` to a matching device archive to link
the GPU files. Only the newly encoded side is reconstructed during these runs.
Keep linked files immutable. Omit these options for an independent build.

## Search and allocate

```bash
"$work/sweep" "$model" "$profile" 8 2-1024-10 2-1152-10 2-640-10 4-1024-11
"$work/catalog" "$model" 2 1024 10 > "$work/catalog.csv"
python3 -B quant/fast/plan.py "$work/catalog.csv" "$work/dense.map" --homes 130 --host-gib 168.125
python3 -B quant/fast/plan.py "$work/catalog.csv" "$work/cold.map" --cold 132
```

[sweep.cpp](sweep.cpp) evaluates held-out GPU-ranked experts in every layer.
The first number after each layout is the sample size, followed by aligned bytes,
bits per weight, projected GiB at 131 GPU experts per layer and seconds.
[catalog.cpp](catalog.cpp) encodes, reconstructs and checks the compact CPU, paired
GPU and dense CPU choices for every expert. The output has one ordered row per
expert, with layer, expert ID and three aligned sizes. It excludes shard headers.
A catalog is exact for its encoding settings. A different stream length or zero
policy needs actual output sizes before the allocation is used.

[plan.py](plan.py) uses NumPy. Its default uses only the shipped profile. It can
choose dense CPU experts under a host budget, or move a cold tail to the GPU
encoding. With `--train` it accepts a subset of named cases from a private trace.
It scores the change in the larger of measured CPU and GPU branch times per
layer, with a penalty for changing placement. The implementation uses bounded
per-layer swaps. Treat the scores as estimates. Check unseen cases and keep the
original order if the benefit fails to transfer. [reuse.py](reuse.py) estimates
causal promotions before capacity padding and transfer costs.

For the fixed profile, `--layer-weights FILE` distributes the same GPU
slot total across layers using 40 positive weights. `--bus-balance` selects
a common cold count up to 132 using the [six-row fused trace](phase2.md)
and [Zen 5 marginal CPU cost](zen5.md). The estimate holds overlap fixed
and approximates route demand by rank. Validate the candidate on the G4.
The candidate's `bus_balance` fields include partition alignment, swap
padding, six-slot upload banks and compact registration. Reserve separate
room for model and runtime workspaces. Match the archive's swap stride
and use the reported `FASTMX_COMPACT` setting, especially with a pin
budget below 144 GiB. The map contains only expert placements.

```bash
python3 -B quant/fast/plan.py "$work/catalog.csv" "$work/calibrated.map" \
    --log "$work/paired01.jsonl" --trace "$work/paired01/routes.csv" \
    --bench "$work/logs/bench-2-1024-10-2" --train code prose reason
python3 -B quant/fast/reuse.py "$work/zero06.jsonl" "$work/zero06/routes.csv" --cold 132
```

Use a map instead of the profile and a GPU count of zero. These are separate
experiments. Choose a new output with sufficient space for each.

```bash
"$work/pack" "$model" "$out-dense" "$work/dense.map" 0 2 1152 10
FASTMX_MERGE_ZERO=1 "$work/pack" "$model" "$out-cold" "$work/cold.map" 0 2 1024 10
```

## Storage contract

All fields are little-endian. Inputs must be trusted, freshly verified artifacts.
Structural checks catch malformed sizes and bounds but do not authenticate files.

| File | Contents |
|---|---|
| Input placement map | 40 × 384 bytes, layer-major. 0 compact CPU, 1 GPU, 2 dense CPU, 3 cold RAM. |
| `cpu/00` … `cpu/39`, `gpu/00` … `gpu/39` | 4,096-byte header with 385 absolute uint64 offsets. Each expert occupies the range between adjacent offsets. Empty on the other tier. Starts aligned to 256 bytes. |
| `tables.bin` | Shared [Tables](../../basalt/src/fmx/format.hpp) with group length, precision, width, magnitude permutations and inverse rANS tables. |
| `zeros-merged` | Present only when the paired encoder normalized signed zeros. |
| `zero-signs.bin` | Only for a normalized row archive. ASCII `FMX1ZS1` plus newline, then one uint32 byte count and that many bytes per expert in layer-major order. CPU1 records are empty. Each payload has one bit per numerical zero in native order, low nibble first and least significant bit first. |
| `complete` | Five bytes, `FMX1` and a newline, written after every layer has been published. |

Keep both shards and the exact table together. A CPU expert's leading magic
selects compact, dense or GPU-coded bytes. Never hand a mixed CPU file to an
unmodified native dot. The active GPU slot count includes cold experts that
execute on the GPU. Use the actual memory and transfer counters for physical residency.

## Small kernel checks

Use the [private replay](../live/README.md#small-cpu-test) to avoid fetching the
model for each new kernel. The CUDA test trains on four experts, checks the other
eight, then rotates through them for 96 timed batches per count after warmup.
It includes the patch kernel. The rotating set is close to the GPU's L2 capacity,
so use the complete engine for performance claims.

```bash
g++ -std=c++20 -O3 -march=native quant/fast/sample.cpp -o "$work/sample"
nvcc -std=c++20 -arch=sm_120 -O3 -lineinfo quant/fast/bench.cu basalt/src/fmx/device.cu -o "$work/bench"
"$work/sample" "$CAPTURE/traces/replay.bin" "$work/sample-data" 2 1024 10
FASTMX_KERNEL=2 "$work/bench" "$CAPTURE/traces/replay.bin" "$work/sample-data"
g++ -std=c++20 -O3 -march=native -fopenmp -Ibasalt/include quant/fast/host_bench.cpp \
    basalt/src/kernels/cpu/mxfp4_avx512.cpp -o "$work/host_bench"
OMP_PROC_BIND=close OMP_PLACES="$(seq 0 47 | sed 's/.*/{&}/' | paste -sd,)" \
    "$work/host_bench" "$CAPTURE/traces/replay.bin" 24 48
```

[bench.sh](bench.sh) builds and sweeps the layout candidates in a fresh
private directory. Run `quant/fast/bench.sh "$CAPTURE/traces/replay.bin" "$work/sweep"`
or append specific layout IDs such as `2-1024-10`. Use the same candidate list
with the offline size sweep when evaluating other hardware.

The unpacking probe uses eight warps for a row packet. The
[fused decode path](foreground.md) uses sixteen. For uniform groups,
kernel 0 uses four warps and a buffered stream, 1 reads directly, 2 uses eight
warps and buffering. Variant 2 needs groups divisible into eight-warp batches
and at most 2,048 table entries. Variant 3 is specific to `2-1024-10`. It
uses four warps for 1–3 experts and twelve for larger batches. Pass `--check`
for paired bytes and write bounds, `--compact` for CPU1, or `--tiled` to extend
the timing sweep to eight experts. Output columns are directory, experts, median
and p95 microseconds, and reconstructed decimal GB/s. The CPU test uses the
first 24 logical CPUs as distinct cores on the observed G4. Check the actual
topology. Set `FASTMX_DENSE=1` to test dense CPU or `FASTMX_SWEEP=1` for prefetch
variants.
