# Compact MXFP4 × Q8 on EPYC 9B45

20 December 2026 · [Measurements](../results/zen5.json) · [Dot](../../basalt/src/fmx/host_dot.hpp) ·
[Benchmark](host_bench.cpp) · [FMX1 archive](README.md)

**Keep 23 physical workers and the existing huge-page hint.** With one to four
CPU experts and 2 MiB pages, the median throughput gain across the four batch
sizes was **2.0% for plain decode, 48.0% for six inputs and 70.0% for eight**.
The six-input gain fell to **16.6%** with another 56 GB/s of host reads.
Plain decode was close to the read limit and its gain under load was within
measurement noise.

These are paired CPU measurements from `5ab653b` and `2d88522` on one
`n4d-standard-48` Spot VM in `us-central1-b`. No G4 was used. The
[historical 131.1 GB/s](results.md) was a native replay during network
activity. The 167.8 GB/s G4 result measured readers
concurrent with real PCIe transfers. Neither is the baseline of this test.
The [long-prompt path](../../basalt/src/fmx/engine.cpp) restores weights for GPU execution.
Eight inputs here exercise the CPU kernel. No serving speedup is inferred.

## What changed

The [CPU1 byte layout](../../basalt/src/fmx/host.hpp) is unchanged. The new scratch buffer keeps
one 64-byte activation vector per token and two FP32 scale values per token
in a shared cache line. For gate/up, six inputs take 35 KiB instead of
90 KiB. Eight take 45 KiB. Each core has 48 KiB of L1 data cache.

The shuffle now returns signed weights. Flipping the Q8 sign bit gives the
unsigned operand `x + 128`. One VNNI dot per weight vector computes
`sum(128 × -w)` for reuse across all inputs. Each token adds
`sum((x + 128) × w)` in the same four-byte lanes. The bias cancels in
integer arithmetic. Even the sum of absolute contributions is bounded by
`4 × 12 × (128 + 255)`, well inside int32. If any Q8 byte is −128, the
batch uses the native wrapping byte negation and absolute weights.
PairScale, integer conversion, scale multiplication, FMA order, horizontal
reduction and SwiGLU retain the native rounding sequence.

Two output vectors share each inner traversal. Seven and eight tokens now
consume the weights in one pass each. A non-temporal prefetch looks 32 cache
lines ahead and stops when the whole iteration would cross the worker's row
range. It avoids fetching the start of another worker's interval.

**No repacking is required.** SHA-256 checks passed for native layers 0 and 1
and for the [certified index and CPU shards](../../startup/results/fmx1.md#certified-iowa-archive).
The parity test read all 242 compact experts directly from the two CPU objects.
Unpacking reproduced every native byte. All 64,677,888 output floats for
1–8 inputs matched Basalt's native single-token AVX-512 reference by
`memcmp`. The [opt-in test](host_test.cpp) adds all 256 ordered exponent
pairs, odd addresses, ragged and cross-tile ranges, 13-token splitting,
signed zero and subnormal Q8 scales, −128 and both clamp settings.
GCC 13 and 14, GCC 13 with ASan and UBSan, the compact and dense replays,
and local `quant/check` passed.

## Timing the work a layer requests

The table gives **baseline → candidate** in native-equivalent decimal GB/s.
It uses 23 workers with core 0 free and 2 MiB pages, the policy already
requested for [streamed](../../basalt/src/fmx/fmx_load.inc) and
[file-based](../../basalt/src/fmx/engine.cpp) allocations. Actual huge-page coverage on a G4
can vary. Each expert counts once, including at eight inputs.

| Inputs | 1 expert | 2 experts | 3 experts | 4 experts | 6 experts | 12 experts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 152.7 → 156.6 | 157.0 → 161.0 | 161.8 → 164.2 | 161.2 → 163.6 | 162.2 → 163.7 | 162.3 → 163.9 |
| 2 | 147.0 → 153.6 | 152.1 → 158.8 | 157.5 → 162.3 | 156.8 → 161.7 | 156.5 → 162.1 | 158.3 → 162.8 |
| 3 | 142.0 → 150.8 | 147.7 → 156.2 | 152.5 → 161.1 | 151.5 → 160.0 | 152.7 → 160.2 | 153.2 → 161.8 |
| 4 | 132.1 → 148.8 | 139.3 → 155.5 | 146.1 → 159.7 | 145.9 → 159.5 | 147.1 → 160.4 | 148.2 → 161.5 |
| 5 | 103.5 → 142.8 | 120.6 → 149.3 | 127.9 → 155.6 | 130.8 → 154.7 | 135.3 → 156.1 | 138.4 → 157.2 |
| 6 | 92.6 → 141.6 | 100.0 → 149.5 | 105.2 → 154.1 | 107.7 → 154.4 | 110.6 → 155.9 | 113.4 → 157.9 |
| 7 | 78.7 → 134.0 | 83.7 → 145.0 | 87.9 → 149.9 | 88.4 → 150.2 | 88.8 → 151.7 | 91.3 → 153.8 |
| 8 | 74.5 → 110.1 | 78.9 → 133.1 | 82.8 → 141.7 | 82.9 → 142.1 | 83.6 → 144.6 | 82.0 → 147.5 |

With three experts, six-input median time fell from **536 to 366 µs per
call**, and p95 from **579 to 401 µs**. That is 178.7 → 122.0 µs per
expert at the median and 193.0 → 133.7 µs at p95. Plain decode saved
about 5 µs per three-expert call. The candidate's corresponding compact
payload rates were 146.2 GB/s for six inputs and 155.8 GB/s for one.
These divide stored bytes by elapsed time. They do not measure DRAM traffic.

<details>
<summary>Median / p95 µs per expert at 23 and 24 workers</summary>

Each cell shows baseline → candidate, rounded to the nearest µs. The
figures use 2 MiB pages without extra readers. Multiply by the expert
count for whole-call time. The JSON preserves three decimal places.

| Workers | Inputs | 1 expert | 2 experts | 3 experts | 4 experts | 6 experts | 12 experts |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 23 | 1 | 123/146 → 120/144 | 120/136 → 117/129 | 116/129 → 114/126 | 117/126 → 115/123 | 116/122 → 115/121 | 116/123 → 115/118 |
| 23 | 2 | 128/151 → 122/145 | 124/135 → 118/134 | 119/133 → 116/131 | 120/130 → 116/125 | 120/128 → 116/123 | 119/123 → 115/120 |
| 23 | 3 | 132/156 → 125/147 | 127/147 → 120/135 | 123/135 → 117/128 | 124/133 → 117/130 | 123/129 → 117/129 | 123/127 → 116/122 |
| 23 | 4 | 142/164 → 126/152 | 135/161 → 121/136 | 129/138 → 118/129 | 129/137 → 118/128 | 128/140 → 117/124 | 127/132 → 116/121 |
| 23 | 5 | 182/203 → 132/154 | 156/180 → 126/144 | 147/166 → 121/130 | 144/161 → 121/132 | 139/154 → 120/128 | 136/145 → 120/124 |
| 23 | 6 | 203/227 → 133/158 | 188/205 → 126/139 | 179/193 → 122/134 | 175/188 → 122/130 | 170/184 → 121/128 | 166/179 → 119/125 |
| 23 | 7 | 239/257 → 140/162 | 225/237 → 130/142 | 214/232 → 125/145 | 213/225 → 125/135 | 212/223 → 124/133 | 206/215 → 122/127 |
| 23 | 8 | 252/272 → 171/194 | 238/252 → 141/153 | 227/237 → 133/141 | 227/238 → 132/141 | 225/236 → 130/140 | 229/241 → 127/136 |
| 24 | 1 | 125/146 → 123/145 | 122/135 → 119/134 | 118/129 → 117/126 | 118/128 → 117/126 | 117/122 → 116/122 | 117/120 → 115/119 |
| 24 | 2 | 130/152 → 125/148 | 125/137 → 121/142 | 120/129 → 117/126 | 121/129 → 117/127 | 119/128 → 117/122 | 119/125 → 116/125 |
| 24 | 3 | 135/157 → 127/150 | 129/141 → 122/136 | 124/132 → 119/128 | 125/133 → 118/126 | 123/141 → 117/125 | 123/127 → 117/121 |
| 24 | 4 | 142/161 → 129/153 | 135/147 → 123/136 | 129/141 → 120/133 | 130/136 → 119/127 | 127/133 → 118/124 | 127/131 → 117/123 |
| 24 | 5 | 173/199 → 133/155 | 147/173 → 127/139 | 138/161 → 122/132 | 135/153 → 122/131 | 131/146 → 120/126 | 130/149 → 120/126 |
| 24 | 6 | 195/218 → 134/155 | 175/200 → 127/141 | 164/184 → 122/130 | 158/178 → 122/130 | 153/178 → 121/130 | 145/169 → 120/124 |
| 24 | 7 | 230/247 → 139/160 | 213/225 → 130/141 | 203/219 → 125/136 | 199/213 → 125/138 | 200/212 → 123/128 | 193/210 → 122/135 |
| 24 | 8 | 242/264 → 164/187 | 227/240 → 138/149 | 216/230 → 131/144 | 213/227 → 129/143 | 213/236 → 127/142 | 218/233 → 126/132 |

</details>

The next table gives the median of the four shape-specific changes for
1–4 experts, weighting each shape equally. Each entry gives **throughput
gain / p95 latency reduction**. Negative reductions mean slower tails.
The [JSON comparison tables](../results/zen5.json) include both page
policies, every shape, median and p95 µs per call and per expert, effective
and compact GB/s, individual run gains and paired pass ratios.

| Inputs | 23 workers | 24 workers | 23 with readers | 24 with readers |
|---:|---:|---:|---:|---:|
| 1 | 2.0% / 2.7% | 1.5% / 1.4% | 0.3% / −0.1% | 0.4% / −0.6% |
| 2 | 3.8% / 2.8% | 3.2% / 2.1% | 2.3% / 2.3% | 1.6% / 2.1% |
| 3 | 5.7% / 5.5% | 5.1% / 3.8% | 4.0% / 3.3% | 3.4% / 3.1% |
| 4 | 10.5% / 6.7% | 9.5% / 6.4% | 11.5% / 9.8% | 9.5% / 8.6% |
| 5 | 22.7% / 20.8% | 14.5% / 18.8% | 15.4% / 13.5% | 13.9% / 11.8% |
| 6 | 48.0% / 30.7% | 36.2% / 29.1% | 16.6% / 14.0% | 15.0% / 12.5% |
| 7 | 70.4% / 38.7% | 63.0% / 36.3% | 25.7% / 20.2% | 24.9% / 19.4% |
| 8 | 70.0% / 39.8% | 64.6% / 37.4% | 26.3% / 19.8% | 24.9% / 19.5% |

Twelve paced AVX-512 readers on CPUs 24, 26, …, 46 streamed separate
64 MiB buffers at **56.00 GB/s combined**. Their counters bracketed each
pair including validation. The readers compete for SMT and cache resources
as well as memory. This stress test cannot predict actual DMA overlap.
At 23 workers, three experts and six inputs, throughput went from 82.7 to
96.3 GB/s with readers. A separate control kept the siblings spinning with
zero payload traffic.

### Controls and limitations

* Each arm traversed the same 24 experts and deterministic synthetic Q8
  inputs in the same order. Twelve experts came from each verified layer.
  The 408 MiB pass exceeds the guest's 96 MiB L3. Repeated copies occupied
  an 86 GiB slab with 256-byte alignment. Each pair picked fresh slots in
  rotation. The source weights were real. The selection and token counts
  are controlled cases, independent of production route frequencies.
* The jobs reproduce the uneven [Basalt MXFP4 intervals](../../basalt/src/kernels/cpu/pool.cpp)
  with a shared dynamic queue. Timing includes the OpenMP team, activation
  preparation, gate/up, SwiGLU and down. Both arms use prequantized down
  inputs. A separate 24-expert holdout included the per-expert dependency,
  Basalt Q8 quantization and waits. Its six-input median gains were 70.6%
  and 46.6% at 23 and 24 workers on 4 KiB pages.
* Each build warmed once per shape. The harness shuffled the 48 shapes
  every round and alternated which build ran first per shape. Four runs
  of 20 pairs per thread count and page policy provided 160–1,920 calls
  per build per shape. The reader test used three runs of 12 pairs.
  Every output was checked outside the timer. All 286,720 isolated and
  129,024 contended timed calls are included. P95 uses nearest rank.
* In the first harness, two copies of the unchanged header compiled
  together differed by up to 19% at three inputs. The final comparison
  links isolated objects. Two unchanged builds had identical
  normalized assembly. Absolute per-cell median differences on 2 MiB
  pages had medians of 0.4% and maxima of 2.5–2.7%. Small decode gains
  merit caution. GCC 14.2 with Zen 5 tuning reproduced the wider gains.
* At 24 workers, two inputs and two experts, pooled p95 rose 3.9% from
  273.1 to 283.7 µs. One run had a long tail in both builds. The other
  three improved, as did a separate reversed-link check (248.3 → 239.6 µs).
  On 4 KiB pages, the 24-worker, 12-expert plain median was 0.25% slower.
  The 23-worker, 4 KiB plain p95 rose by up to 1.9% across small calls.

## What limited the dots

The guest exposed one NUMA node, AVX-512 VNNI and BF16, and three 32 MiB
L3 groups on physical CPUs 0–7, 8–15 and 16–23. Siblings were `i+24`.
The 23-worker runs pinned CPUs 1–23. Each STREAM-style pass read 768 MiB
with four 64-byte loads per iteration. Medians use four runs of 31 passes
after warmup. The GHz estimate uses a dependent integer-add chain under
all-worker load. The invariant TSC ran at 2.696 GHz. Vector clocks and
hardware counters were unavailable.

| Workers | 4 KiB GB/s | 2 MiB hint GB/s | Estimated GHz | Active fork/join µs | Active barrier µs |
|---:|---:|---:|---:|---:|---:|
| 23 | 165.1 | 164.9 | 4.07 | 4.37 | 1.00 |
| 24 | 167.8 | 166.4 | 4.06 | 4.55 | 0.96 |
| 48 | 169.0 | 169.0 | 3.88 | 7.77 | 1.19 |

* Bandwidth moved between runs. The 23-worker 4 KiB read medians ranged
  from 163.9 to 260.0 GB/s. Use within-run comparisons. Passive fork/join
  took 37.3 and 38.7 µs at 23 and 24 workers. Active team overhead was a
  small fraction of a one-expert call. Basalt's persistent pool handles
  decode independently of OpenMP's wait policy.
* `perf stat` reported unsupported cycles, instructions, cache misses and
  dTLB load misses. At six inputs and three experts, software CPU-clock
  sampling put 65% of baseline samples in gate/up compute and 23% in down
  batch, versus 61% and 30% after tuning. These include inlined work.
* On one core, eight independent ZMM chains sustained about 0.135 ns per
  VNNI dot or FMA and 0.122 ns per byte shuffle, FP multiply or conversion.
  In a repeated two-row baseline loop, substituting a constant scale cut
  one-input time from 0.944 to 0.546 ns per 64 weights. Omitting nibble
  unpack gave 0.783 ns. At six inputs, removing any one of the tested
  operations left about 4.6 ns. These artificial omissions change the
  computation and instruction scheduling. Their timings cannot be added.
* The smaller Q8 working set and prefetching helped together. With four
  experts and six inputs in a 24-worker screening run, the old preparation
  with bounded prefetch reached 132 GB/s, biasing Q8 with expanded scales reached 172,
  and compact scales reached 207. Four simultaneous outputs reached 182.
  Four outputs at eight inputs would need all 32 ZMM registers just for
  accumulators. T0 and NTA sweeps favored 32-line NTA as a compromise.
  At one expert and one input, stopping hints at the task boundary gave
  166 GB/s versus 162 unbounded and 151 with 80-line lookahead. Neither
  alternate exponent expansion nor integer scale adjustment won consistently.

## G4 integration

Use the header with the existing archive. **No new engine flag is needed.**
The loader's `anonymous()` already calls `madvise(MADV_HUGEPAGE)`. The
86 GiB guest mappings showed 90,177,536 KiB of anonymous huge pages with
the hint and zero with `MADV_NOHUGEPAGE`. On the tuned build, directly
alternating two 43 GiB halves gave median gains of 1.8% and 1.3% across
the small shapes at 23 and 24 workers. Random 768 MiB pointer-chase latency
fell from 146 to 123 ns. This measures the page policy's combined effects.

Keep the existing pool's L3 affinity and dynamic claims. In a separate
comparison of identical tasks, round-robin static scheduling was 4.1% and
1.9% slower in median throughput at 23 and 24 workers. Giving each CCD
contiguous bands of long and short tasks was 3.7% and 1.9% slower. A
shuffled 23/24/48-worker comparison on published compact bytes found no
consistent small-call win from SMT. Retaining a core for submission is
the prudent starting point. Only a separate G4 serving run could establish
the end-to-end impact.

## Reproduce the primary comparison

Use a private Linux CPU guest with the topology above, an 86 GiB allocation
plus headroom, and [verified layers](../cpu.md). Run from the repository root
in Bash. This comparison needs the original `host_dot.hpp` from the
historical baseline, which is outside this snapshot. Set `BASELINE_HEADER`
to a local copy. Keep artifacts outside the checkout. Omit the final page argument for the small ring alone.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
model=/mnt/quant/zen5
bash cloud/ds41_download/build
python3 -uB quant/fetch.py "$model" --backend curl --verify --layers 0 1
cp "$BASELINE_HEADER" "$work/frozen.hpp"
cxx=(g++ -std=c++20 -O3 -march=native -fopenmp -Ibasalt/include -Ibasalt/src/fmx -I"$work")
bench=quant/fast/host_bench.cpp
"${cxx[@]}" -c basalt/src/kernels/cpu/mxfp4_avx512.cpp -o "$work/native.o"
"${cxx[@]}" -DFASTMX_TEST_DOT quant/fast/host_test.cpp "$work/native.o" -o "$work/test"
"$work/test"
"${cxx[@]}" -Dfastmx=original -DFASTMX_DOT_HEADER='"frozen.hpp"' -c "$bench" -o "$work/base.o"
"${cxx[@]}" -Dfastmx=candidate -DFASTMX_DOT_HEADER='"host_dot.hpp"' -c "$bench" -o "$work/new.o"
"${cxx[@]}" -DFASTMX_PAIRED "$bench" "$work/native.o" "$work/base.o" "$work/new.o" -o "$work/paired"
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_WAIT_POLICY=active OMP_SCHEDULE=dynamic,1
for r in 0 1 2 3; do
    workers=(23 24)
    if ((r == 1 || r == 2)); then workers=(24 23); fi
    for t in "${workers[@]}"; do
        export OMP_NUM_THREADS=$t
        export OMP_PLACES=$(seq $((24-t)) 23 | sed 's/.*/{&}/' | paste -sd,)
        pages=(2048 4)
        if (((r+t)%2)); then pages=(4 2048); fi
        for p in "${pages[@]}"; do
            "$work/paired" --layers "$model" "$t" 20 "$p" > "$work/$r-$t-$p.jsonl"
        done
    done
done
```

Group the JSONL records by `threads, page_kib, nt, experts, mode` and pool
`call_us`. Divide each latency statistic by `experts` for µs per expert.
Native-equivalent GB/s is `18800.64 × experts / median_call_us`. For compact
GB/s replace 18800.64 with `pass_bytes / 24000`. For the paired statistic,
divide the sum of baseline call times by the candidate sum in each matching
file, shape and pair, then take the median ratio across pairs.
