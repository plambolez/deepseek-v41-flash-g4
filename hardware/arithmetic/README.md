# Arithmetic on NVIDIA SM 120

The G4 target is compute capability 12.0. For a CUDA kernel three different questions matter. Does the toolchain accept the operation? What machine instructions did it emit? How fast and how accurately do they run under this workload? This chapter has answers from specifications and source inspection for the first question, along with tests for the other two. **No measured G4 rates.**

* [Formats, conversions and error isolation](formats.md)
* [Block scales, register layout and a one-warp correctness probe](fragments.md)
* [Source walk through a staged GEMM, sparse instructions and experiment design](kernels.md)

## Which arithmetic path is actually available?

**Specified.** The following are representative warp operations from [PTX ISA 9.1, §9.7.14.5.14](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) and [Tables 35–37](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-block-scaling). Dimensions below are logical `M×N×K` for one dense warp instruction. A row is a legal PTX interface. A compiler can expand an instruction or generate an emulation sequence. Confirm the machine path separately.

| Operand type | Warp `mma.sync.aligned` shapes | Result and accumulator | Special case |
|---|---|---|---|
| FP64 | 8×8×4, 16×8×4/8/16 | FP64 | The 16×8 shapes require a compiler register allowance of at least 64. Verify the resulting instruction sequence before modeling throughput. |
| TF32 | 16×8×4/8 | FP32 | Convert FP32 operands explicitly before issuing TF32 MMA. |
| FP16 | 16×8×8/16 | Matching FP16 or FP32 | Legacy 8×8×4 FP16 computes **four** small products per warp and was tuned for SM 70. |
| BF16 | 16×8×8/16 | FP32 | Wider exponent range and less fractional precision than FP16. |
| E4M3, E5M2 | 16×8×16/32 | Matching FP16 or FP32 | Includes mixed FP8 operands. |
| `kind::f8f6f4` | 16×8×32 | Matching FP16 or FP32 | A and B independently select E4M3, E5M2, E3M2, E2M3 or E2M1. Byte containers. |
| `kind::mxf8f6f4` | 16×8×32 | FP32 | Same input choices, one UE8M0 scale for each 32 values. |
| `kind::mxf4` | 16×8×64 | FP32 | Both E2M1, packed pairs, two UE8M0 scales. |
| `kind::mxf4nvf4` | 16×8×64 | FP32 | Both E2M1. UE8M0 ×2 or UE4M3 ×4. PTX 9.1 adds UE8M0 ×4. |
| Signed or unsigned INT8 | 8×8×16, 16×8×16/32 | INT32 | A/B signedness independent. Overflow wraps unless `.satfinite` clamps to INT32 limits. |
| Signed or unsigned INT4 | 8×8×32, 16×8×32/64 | INT32 | Inspect packing, widening and executed INT8 instructions. |
| Binary | 8×8×128, 16×8×128/256 | INT32 | `xor.popc` computes Hamming distance, `and.popc` set intersection count, each plus C. |

For a ±1 dot product encoded as bits, recover `K − 2 × HammingDistance` with initial C zero. Either mask unused bits or pad both operands identically and use the original K. For a full-scale signed INT8 dot with C zero the worst positive product is 16,384. A guaranteed bound for arbitrary inputs is K ≤ 131,071. Larger K requires input bounds, checked partial reductions or widening. Saturating every tile can lose information even when the final sum fits after cancellation.

### Architecture and version traps

* Warp block scaling, `.kind`, FP4 and FP6 MMA appeared in PTX 8.7 with `sm_120a`. Dense forms also have `sm_120f` support from PTX 8.8. An ordinary `sm_120` build or an integer `__CUDA_ARCH__ == 1200` test alone does not establish feature availability. For the sparse packed FP4 forms, [§9.7.14.6 target notes](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-sparse-mma) still specify `sm_120a` and `sm_121a` explicitly, also in [PTX 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-sparse-mma).
* Use warp registers for these multiplicands, scales and accumulators. Do not copy an SM 100 `tcgen05.mma` kernel with TMEM, or an SM 90a `wgmma` instruction, onto SM 120. [PTX §9.7.15 and §9.7.16](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html) list the target sets. An [NVIDIA profiler engineer's explanation](https://forums.developer.nvidia.com/t/questions-about-sm-pipe-cycles-active-metrics/345730) distinguishes the warp tensor pipe from the UTC issue path. Check available counters on the actual device.
* [Community disassembly and later experimental reports](https://forums.developer.nvidia.com/t/does-blackwell-support-int4-native/326513) discuss lowering INT4 and binary MMA into longer sequences and an undocumented integer-like FP4 encoding. These concern different instructions, targets and toolchains. Neither an experimental encoding nor a successful PTX compile establishes supported native signed INT4 throughput on G4. For a falsifiable check, compile isolated INT4, INT8 and FP4 kernels with live inputs and observable results, count widening, permute and multiply instructions in each inner loop, then test extrema including −8 and saturation. Record both useful products and issued instructions.

### Alternatives within one thread

**Specified.** [Scalar and paired FMA](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#floating-point-instructions-fma), [packed half and BF16](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#half-precision-floating-point-instructions-fma), [mixed precision FMA](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#mixed-precision-floating-point-instructions-fma) and [DP4A](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a) have different arithmetic contracts.

* `fma.rn.f32` fuses the product and add with one rounding. `fma.rn.f32x2` operates on two float lanes packed in a 64-bit register operand. Test whether pairing reduces issued instructions or changes register pressure. `float2` storage alone promises no paired FMA.
* `__hfma2` computes two independent half operations with half results. A packed partial sum can round or overflow on every step. Compare against `fma.rn.f32.f16` or `fma.rn.f32.bf16` with a separate FP32 accumulator, and against explicit expansion to float. These mixed and paired FP32 PTX forms require SM 100 or above and PTX 8.6. Disassemble each on SM 120.
* `__dp4a` consumes four packed byte pairs and adds their dot to an integer accumulator within the thread. Good control for a short irregular dot where issuing whole warp tiles wastes work. Count the cost of extracting, sign-extending, shifting and zero-point correction. For affine scales, expand `Σ(a − za)(b − zb) = Σab − zb Σa − za Σb + K za zb`. Reuse sums only across regions with identical zero points and grouping.
* Where the kernel exposes little independent work, compare a single dependency chain against 2, 4 and 8 accumulators before unrolling across multiple tiles. Report output error too. Reassociation changes rounding, and additional live registers can reduce active warps.
