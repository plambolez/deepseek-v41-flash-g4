# CPU preparation and quality probes

[Aggregates](results/cpu.json) · [G4 results](README.md) · [Cloud operations](../cloud/README.md#spot-capacity-and-quotas)

All sizes below cover the 543,581,798,400 routed weights, including all
three matrices for each of the 15,360 experts. A native block has 32
E2M1 codes and a shared E8M0 exponent. The two CPU VMs verified the same
expert section SHA-256,
`5565e69f2ab8deb1a2aa294f3cd0f5d7b6e92d19378b748a07b6100f4dddab12`.
See [model identity](../MODEL.md) for the complete reference pair.

## Full scans

| Representation | Bits per weight | GiB | Reconstruction |
|---|---:|---:|---|
| Native | 4.2500 | 268.95 | Reference |
| Compact exponents, original codes | 4.0324 | 255.18 | Bit-exact |
| Context rANS, 4 states | 3.7516 | 237.41 | Bit-exact |
| Context rANS, 32 states | 3.7632 | 238.14 | Bit-exact |
| Context rANS, 4 states, merge zeros | 3.6359 | 230.08 | Same numerical values |
| Context rANS, 32 states, merge zeros | 3.6474 | 230.81 | Same numerical values |
| Round selected half-integers then rANS | 3.3871 | 214.34 | 5.61% weight error |
| Adaptive 3-bit palette | 3.2522 | 205.80 | 11.03% weight error |
| Coarser rounding then rANS | 3.0941 | 195.80 | 9.95% weight error |

Weight error is relative RMS on experts 16–383 of each layer, normalized
by their original weight energy. The lossy schemes were evaluated offline.
They have no measured end-to-end accuracy score. The G4 inference
experiments used native precision throughout.

* **Exponents.** Just 21,215,381 of 16,986,931,200 blocks used a value
  outside 120 and 121. One bit per block, a 16-bit exception record and
  an index per 16 rows saved 13.77 GiB. Every exponent was checked.
  The compact figure above precedes matrix alignment. [Placement](placement.md)
  charges alignment separately.
* **Entropy.** In 30.8% of all blocks the exponent was 120 and magnitudes
  0.5 and 1.5 were absent. An extra bit per block separates that population.
  Context tables were fitted to whole-model counts for lossless coding.
  Relative to tables based on exponent alone the four-state bit-exact
  stream saved 4.84 GiB. For the reported rANS sizes we count actual output
  words, states, offsets, flags, patches, matrix padding, layer directories
  and shared parameters. The 32-state form also supports 16-row random
  access. Merging signed zeros changes their underlying codes. On C4N all
  149,422,080 linear rows gave identical bits under the AVX-512 row kernel
  on a deterministic Q8 input per worker and group of four layers.
* **Palette search.** [Training](train.cpp) fits 127 eight-level palettes
  per common exponent, retaining the best fixed palette as an option.
  A selector byte plus 12 index bytes and occasional raw literals encode
  a block. The held-out weight error fell from 15.29% with a fixed palette
  to 11.03%. The complete aligned 3-bit file experiment checked every
  reconstructed block, including exact exceptions. [Vector quantization](vq.cpp)
  of four weights at a time gave 11.15–11.16% for a fixed mixture of
  12- and 13-bit indices. [Choosing](mix.cpp) between those two rates
  and raw values per block reached 10.35–10.56% near 3.25 bpw before
  indexing and alignment. The mixed rates are estimates from a price sweep.
* **Activation weighting.** [Two](live/activations.cpp) [checks](live/weighted.cpp)
  used single-token route inputs from three public prompts. Each prompt
  was held out once, giving 20,160 gate or up projections in double
  precision. With the same palette format, 25% input-energy weighting
  reduced relative projection error from 9.593% to 9.527%. At 50% the
  result was 9.541%, versus 9.707% after shifting the calibration by
  half a layer's input channels. Full weighting worsened it to 9.895%.
  The separate half-and-half rounding experiment improved from about
  6.69% to 6.62% with calibration. No down projection or downstream
  propagation is included. The counting prompt dominates this sample.
* **Permutations.** [order.cpp](order.cpp) models consistent permutations
  of gate and up rows and matching down columns within a 32-neuron block.
  This preserves the shared scale and real-arithmetic function. Floating
  point accumulation order can change. Sorting reduced an estimated
  eight-lane stride penalty by just 0.61 GiB. Protecting the best 8 of 32
  neurons removed 30.27% of the rounding rule's squared error, versus
  25.00% for a fixed eight. These are potential savings before runtime costs.

## Where the compute helped

The `n4d-highmem-48` and G4 exposed the AMD EPYC 9B45, with 24 physical
cores. The N4D read the 268.95 GiB section in 78.0 s and finished with
the serial checksum at 238.0 s. The `c4n-standard-192` exposed two
48-core Xeon Platinum 8581C sockets with SMT and four NUMA nodes. It
read in 69.2 s and finished with checksum at 262.5 s. These single runs
had different concurrency and cache conditions.

On C4N, initial allocation gave the four nodes about 174, 91, 1.4 and
2.6 GiB. [place.cpp](place.cpp) verified a first-touch copy and ended
with 67.24 GiB per node. The later fetch option `--numa` was checked on
four layers. It pins the writing process before spawning reader threads.

| Local four-layer palette selection | 96 threads | 192 threads |
|---|---:|---:|
| Reference | 3.276 s | 2.709 s |
| AVX-512 VNNI | 0.874 s | 0.793 s |
| AMX INT8 | 0.977 s | 0.724 s |

[compare.cpp](compare.cpp) compared every selected tag. It alternated
order for four timed passes after warmup. Remapping source reads to the
opposite socket changed little for this particular compute-heavy operation.
The full aligned adaptive pack plus checks took 27.86 s for the timed
batches with VNNI. C4N built and verified the bit-exact CPU complement
in about 60 s excluding the independent scalar readback and hashing.
This preparation acceleration does not transfer directly to the AMD G4.

On the N4D, 80 matrices per shape and 23 threads gave 3.87–3.88 ms for
native rows, 3.44–3.49 ms for the prepacked compact-exponent dot and
4.57–4.64 ms for the adaptive 3-bit dot. These are medians of 12 passes
on synthetic Q8 inputs. On a C4N node the numerical-lossless entropy
decoder plus dot took 118–121 ms with four states and 25–26 ms with 32,
against 4.79–4.86 ms native. Four simultaneous NUMA-local copies of the
benchmark gave 30.8–31.4 ms per node for 32 states. The [G4 replay](live/README.md)
measures the target CPU with actual routed inputs.

## Reproduce selected CPU probes

Use the [cloud guide](../cloud/README.md#spot-capacity-and-quotas) to check quota, capacity, pricing and
resource ownership. The original C4N run used an Ubuntu 24.04 x86 image,
30 GB Hyperdisk Balanced, gVNIC, [reader](../cloud/README.md) account,
`storage-ro`, `--metadata-from-file=startup-script=quant/guest.sh` and
a one-hour Spot deletion cap. Keep the executable directory on the boot
disk. Check `findmnt /mnt/quant` before staging. Use a private subdirectory
in the scratch tmpfs. Redirect SSH stdout locally to keep flushed results
after a Spot interruption. Only whole layer files count as resumable.
Export [the bucket and both native generation pins](../cloud/README.md#configure-your-project)
in the guest shell. Include the [shared downloader](../cloud/ds41_download/README.md) and
its reference with the quant scripts. The current reader adapts to the
guest and uses optional layer checks. Use `--verify-only` for a later
local check. See the [new measurements](../startup/results/download.md).

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
data=/mnt/quant/run
cloud/ds41_download/build
python3 -uB quant/fetch.py "$data" --verify
cxx=(g++ -O3 -march=native -std=c++20 -fopenmp)
for tool in profile check_scales train score; do
    "${cxx[@]}" "quant/$tool.cpp" -o "$work/$tool"
done
layers=({0..39})
"$work/profile" "$data" "${layers[@]}" > "$work/profile.jsonl"
"$work/check_scales" "$data" "${layers[@]}" > "$work/scales.jsonl"
"$work/train" "$data" "$work/books.txt"
"$work/score" "$data" "$work/books.txt" "${layers[@]}" > "$work/score.jsonl"
```

The commands below depend on the exact C4N topology verified by
[c4n.hpp](c4n.hpp). The N4D run used eight processes and six threads
for fetch. The general profile, scale, train and score steps run on both.
Keep `OMP_DYNAMIC=FALSE` for the fixed 192-worker experiments.

```bash
export OMP_NUM_THREADS=192 OMP_DYNAMIC=FALSE
for tool in compare ans pack patterns order vq mix live/archive live/check_archive; do
    "${cxx[@]}" "quant/$tool.cpp" -o "$work/${tool##*/}"
done
"${cxx[@]}" -DMX_VECTOR_ANS quant/ans.cpp -o "$work/vec"
"$work/compare" "$data" "$work/books.txt"
"$work/vec" "$data" quant/results/contexts.txt 0 10 expert
profile=basalt/data/profiles/deepseek41-40x384.prof
out=/mnt/quant/run/archive-exact
"$work/archive" "$data" quant/results/contexts.txt "$profile" 114 "$out" exact
(cd "$out" && sha256sum [0-9][0-9]) | diff -u quant/results/exact.sha256 -
"$work/check_archive" "$data" quant/results/contexts.txt "$out" exact
```

Use a fresh destination. Build **one** full output at a time. Keeping
the 205.8 GiB adaptive output, native input and a new archive together
caused an OOM on the first attempt. The exact build passed after clearing
the experiment's old scratch outputs. The interactive guest's `/dev/shm`
also lost earlier files across logouts. The dedicated `/mnt/quant` mount
and keeping the build and verification in one invocation avoid that issue.

[report.py](report.py) aggregates the original logs. The `cross` projection
columns are near, fit, alternating orders and activation-aware. `weighted`
contains 0%, 25%, 50%, 100% calibration. `sensitivity` contains shifted 50%,
matched 50% and two deliberately in-sample upper bounds. The `vq` values
are 12-bit, 13-bit and fixed mixed tuple error. Reading `.jsonl` or `.csv`
files from a new sweep requires matching experiment settings and labels.
