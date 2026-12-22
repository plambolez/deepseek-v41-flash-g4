# Zen 5 execution and C++ kernels

## Dispatch on operations

The [AMD family white paper](https://docs.amd.com/api/khub/documents/UIqhAbjRhgnzgzzdVU4pUw/content#page=8) describes dual fetch, an eight-wide integer pipeline and six floating-point/vector pipelines. These counts refer to different stages and instruction classes. A recurrence can strand all but one execution unit. A long unrolled loop can exchange branch overhead for front-end pressure. For short irregular functions compare inlining only the common path against whole-loop unrolling. Track code bytes, spills and branches as well as operations per second.

AMD explicitly describes a BIOS option to execute AVX-512 across two sequential 256-bit cycles. **Instruction availability and execution width are separate questions.** The guest has no evidence here of the setting. The same paper excludes AVX-512 FP16 from its compatibility claim. FP16 conversion, BF16 dot products and true FP16 arithmetic each need a separate check.

For x86 dispatch, see the [CPUID tables](https://www.felixcloutier.com/x86/cpuid), [XGETBV](https://www.felixcloutier.com/x86/xgetbv) and [GCC CPU built-ins](https://gcc.gnu.org/onlinedocs/gcc/x86-Built-in-Functions.html). Check leaf availability, including subleaf count for leaf 7. Check OSXSAVE before executing XGETBV. With ECX zero, XCR0 bits 1 and 2 must be set for AVX. AVX-512 also requires bits 5, 6, 7 (combined mask 0xe6). Inspect every feature used by emitted code.

| Operation | CPUID features to check in addition to appropriate OS state | Pitfall |
|---|---|---|
| 256-bit float FMA | 1:ECX AVX bit 28 + FMA bit 12 | AVX2 integer instructions require 7.0:EBX bit 5 separately |
| FP16 to/from FP32 with VEX conversion | 1:ECX AVX and F16C bit 29 | Conversion cost may dominate a short inner loop |
| ZMM FP32/64 arithmetic | 7.0:EBX AVX512F bit 16 | Some integer operations require DQ bit 17, byte/word operations BW bit 30, narrow EVEX forms VL bit 31 |
| ZMM unsigned-byte × signed-byte dot | AVX512F + 7.0:ECX VNNI bit 11 | Distinct from VEX AVX-VNNI. Check any extra unpacking ops |
| ZMM paired BF16 dot | AVX512F + 7.1:EAX BF16 bit 5 | Pair grouping matters. Test against the specified rounding path |
| Byte permutations such as VPERMB | AVX512F + 7.0:ECX VBMI bit 1 | PSHUFB tables are confined to 128-bit lanes |
| Native half arithmetic | 7.0:EDX AVX512_FP16 bit 23 and dependencies | Keep a conversion + FP32 fallback |

Build the resolver at the portable baseline. Put variants in separate translation units or target-annotated functions with pointer/scalar interfaces. A resolver compiled with `-march=native` may already execute a forbidden instruction before the branch. GCC ordinarily initializes built-ins before main. An early IFUNC resolver must call `__builtin_cpu_init()`. Audit the linked executable with LTO enabled.

## Evidence for choosing accumulator count

The following are **external Zen 5 register-only measurements** from the AMD Zen 5 sections on uops.info. Reciprocal throughput measures independent instructions. Latency here follows the accumulating operand. Compare the operand paths and exact masking form before reusing a number. The site's documentation column differs for two cases. [AMD 58455 rev 1.00](https://docs.amd.com/v/u/en-US/58455_1.00) is the upstream optimization-guide package.

| Instruction form | Measured dependency cycles | Measured cycles/instruction | Implied independent chains |
|---|---:|---:|---:|
| [VFMADD231PS ZMM register inputs](https://www.uops.info/html-instr/VFMADD231PS_ZMM_ZMM_ZMM.html) | 3 (documentation column 4) | 0.5 | 6 or test 8 |
| [VDPBF16PS ZMM register inputs](https://uops.info/html-instr/VDPBF16PS_ZMM_ZMM_ZMM.html) | 5 (documentation column 6) | 0.5 | 10 or test 12 |
| [VPDPBUSD ZMM, merge mask, register inputs](https://uops.info/html-instr/VPDPBUSD_ZMM_K_ZMM_ZMM.html) | 3 for accumulator, 4 for mask | 0.5 | 6 for stable mask |

Calculated minimum chains ≈ dependency latency divided by reciprocal throughput. All three measurements map to FP0/1. Mixing them cannot simply add the independent peak rates. Allow space for pointer updates, loads, conversions, reductions, tail masks, loop control and other instructions. Additional chains eventually spill or increase reduction overhead.

### Run the independent-chain probe

From this directory on a Linux x86-64 guest, choose one allowed CPU and keep its sibling quiet. The default below picks the lowest allowed ID.

```bash
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
c++ --version
c++ -O3 -march=x86-64 -std=c++17 -Wall -Wextra fma.cpp -o fma
sha256sum fma.cpp fma
objdump -drwC -Mintel fma | grep -E 'vfmadd231ps|xgetbv'
taskset -c "$cpu" ./fma
```

[The probe](fma.cpp) checks CPUID and XCR0, keeps arrays out of the hot loop, uses independent destinations, warms once, alternates width order and validates each lane after every sample. Exact addition of one for 2²⁰ iterations avoids rounding ambiguity. Timings include setup, the back edge and final stores. Compare median and range by chain count. A falling ns/instruction curve with a plateau suggests sufficient independent work. Compare both widths at the plateau. Equal instruction rates imply double lane work for ZMM. A half-rate ZMM result warrants more tests before inferring why. Repeat under sibling load, all-core load and long mixed runs with widths in reversed order. Frequency, scheduling and shared resources confound width inference. The test never reports core cycles from the TSC.

## Feed the vector pipes

* A streaming FP32 dot product consumes 128 bytes for two ZMM vectors and performs 32 FLOPs per FMA, or **0.25 FLOP/B** before final reduction. Matching two such FMAs each cycle requires 256 input B/cycle at the level supplying both inputs. Measure two-array read bandwidth separately. A register ceiling alone gives no streaming prediction.
* An outer product reuses both operands. With a 32 × 12 FP32 output tile, a K step consumes 44 floats when packed and perfectly reused, producing 768 FLOPs. That gives 4.36 FLOP/B at the microkernel input, before packing and output traffic. The tile consumes 24 of 32 architectural ZMM registers if held entirely in vector accumulators. Remaining registers must cover operands and temporaries.
* [AMD BLIS 5.0 Zen 5 context](https://github.com/amd/blis/blob/5.0/config/zen5/bli_cntx_init_zen5.c#L70-L100) registers a 32 × 12 SGEMM kernel and 8 × 24 DGEMM kernel, plus distinct kernels for triangular solves. [Other paths](https://github.com/amd/blis/blob/5.0/config/zen5/bli_cntx_init_zen5.c#L274-L315) include 6 × 64 SGEMM and 24 × 8 DGEMM depending on layout. Kernel names can retain an earlier architecture. Inspect the active dispatch, packing and threshold functions. Time packing separately and end to end. For R reuses require `T_pack + R × T_packed < R × T_direct`.
* With VPDPBUSD each dword gets four unsigned × signed byte products. For signed input x, XOR the byte with 0x80 to represent x+128, then subtract 128 × sum(weights) over the same reduction group. Precompute that sum for reusable weights. For zero initial accumulator and worst absolute product 255 × 128, at most 65,793 products fit the conservative signed 32-bit bound (65,792 rounded down to complete groups). Bias, partial sums and correction must fit too. Use wider scalar references. Saturating intermediate algorithms can disagree even if the final mathematical sum fits.
* For shuffled or gathered data test contiguous packing, scalar lookup and gather at fixed useful bytes. Report unique cache lines and pages per vector. Sixteen useful floats on sixteen cold 64-byte lines deliver at most 1/16 utilization before reuse. A vector opcode cannot recover wasted bytes.

## Compile, inspect and challenge

[GCC 14 introduced znver5](https://gcc.gnu.org/gcc-14/changes.html). Check the installed compiler before using the target. For a guest-only build inspect what `-march=native` actually enables. `-mtune` controls scheduling and costs within the allowed ISA. Compare widths with identical arithmetic rules.

```bash
g++ -Q -O3 -march=native --help=target
for w in 256 512; do
    g++ -O3 -march=native -mprefer-vector-width="$w" -ffp-contract=off \
        -fopt-info-vec-all="gcc-$w.txt" -c kernel.cpp -o "gcc-$w.o"
    clang++ -O3 -march=native -mprefer-vector-width="$w" -ffp-contract=off \
        -Rpass=loop-vectorize -Rpass-missed=loop-vectorize \
        -Rpass-analysis=loop-vectorize -c kernel.cpp -o "clang-$w.o" 2>"clang-$w.txt"
    objdump -drwC -Mintel "gcc-$w.o"
    objdump -drwC -Mintel "clang-$w.o"
done
```

Substitute the source being tested. Check [LLVM vectorizer remarks](https://llvm.org/docs/Vectorizers.html) against loop assembly. Look for versioned alias checks, scalar tails, stack traffic inside the loop, horizontal reductions on every iteration and excess broadcast loads. Prove alignment before `std::assume_aligned`, and non-aliasing before compiler-specific `__restrict__`. Avoid type-punning through incompatible pointers. Use masked loads for a valid tail or a scalar remainder. Test zero length, each lane boundary ±1, misalignment, page boundaries and a guard page. Check ties, cancellation, infinities, signed zero, NaNs, subnormals, floating-point environment and contraction separately. Record MXCSR including FTZ and DAZ per worker. FMA contraction and reassociation are distinct numerical changes.
