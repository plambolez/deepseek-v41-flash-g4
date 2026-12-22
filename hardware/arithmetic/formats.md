# Encoding and numerical behavior

**Specified.** Use the [OCP MX 1.0 specification, sections 5–6](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) for interchange, the [CUDA Math API](https://docs.nvidia.com/cuda/cuda-math-api/) for C++ conversion behavior, and [PTX conversion semantics](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt) for each instruction's packing, rounding and exceptional cases. Different FP8 encodings with similar names can disagree on signed zero, exponent bias and reserved bit patterns.

| Element | Bias | Smallest positive subnormal | Smallest positive normal | Maximum finite | Specials |
|---|---:|---:|---:|---:|---|
| E2M1 | 1 | 0.5 | 1 | 6 | Signed zero, no Inf or NaN |
| E2M3 | 1 | 0.125 | 1 | 7.5 | Signed zero, no Inf or NaN |
| E3M2 | 3 | 0.0625 | 0.25 | 28 | Signed zero, no Inf or NaN |
| E4M3 | 7 | 2⁻⁹ | 2⁻⁶ | 448 | Signed zero, 0x7f and 0xff NaN, no Inf |
| E5M2 | 15 | 2⁻¹⁶ | 2⁻¹⁴ | 57,344 | Signed zero, Inf and NaN |
| FP16 | 15 | 2⁻²⁴ | 2⁻¹⁴ | 65,504 | IEEE binary16 encoding |
| BF16 | 127 | 2⁻¹³³ | 2⁻¹²⁶ | (2 − 2⁻⁷) × 2¹²⁷ | Signed zero, Inf and NaN |

* E2M1 has magnitudes `[0, 0.5, 1, 1.5, 2, 3, 4, 6]` indexed by bits 0–2. Bit 3 negates. `0x8` is negative zero. A signed 4-bit integer cast interprets it as −8. A 16-entry table is a useful scalar oracle.
* E8M0 is exponent-only. Decode byte `s` as `2^(s−127)` for 0…254. `0xff` is NaN and `0x00` represents 2⁻¹²⁷. Never rely on clearing scale bytes to zero the decoded data. Zero the payload for tails and use valid scales. Decode sufficiently widely in a reference implementation because multiplying two such scales in FP32 can underflow or overflow before the dot product.
* [NVFP4](https://developer.nvidia.com/nvfp4) uses E2M1 with a nonnegative E4M3 block scale per 16 and an outer FP32 tensor scale. With **dequantization** scales, `x = payload × block × tensor`. A typical GEMM can fold the product of two outer scales into alpha if the epilogue implements precisely that algebra. API fields sometimes describe reciprocal quantization scales. Verify direction, especially around beta, bias and output quantization.
* OCP MXFP4/6/8 use 32 elements per E8M0. Tight payload plus scale costs 17, 25 and 33 bytes per group respectively. NVFP4 costs 9 bytes per 16 plus the outer scale. **Calculated**, excluding padding, separate allocation alignment and any transformed copy. A C++ object representing one sub-byte element can take a full byte. Test actual container sizes and strides, including partially filled words.

## Conversion has an order

1. Decide which contiguous values share a scale along K. Transposing an already quantized operand can change group membership. Reordering bytes suffices only if every output group still contains the original values and shares its scale. Otherwise compare re-quantization from the original high-precision tensor with quantizing a previously reconstructed input.
2. Select a documented scale rule. For example, a conservative E8M0 rule for nonzero finite blocks is to round `amax / max_finite` upward to a power of two and clamp its exponent. Encode zero blocks explicitly. Other MX conversion rules exist. [cuBLAS §3.1.4.4.1](https://docs.nvidia.com/cuda/archive/13.1.1/cublas/index.html#element-1d-block-scaling-for-fp8-and-fp4-data-types) gives its output quantizer. [CUDA 12.9 release notes](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/) discuss E8M0 conversion rounding. Quantize using the **encoded then decoded** scale.
3. For `cvt.rn.satfinite.e2m1x2.f32 d, a, b` the first source becomes the high nibble and the second the low one. With two half lanes in a packed source the corresponding lane order is preserved. To put 1 in the low nibble and 4 in the high nibble, pass 4 then 1 and expect `0x62`. A PTX `.b8` temporary may be needed inside inline assembly. Use wider C++ operands at the boundary. [CUDA FP4 intrinsics](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__FP4.html) provide an alternative.
4. Distinguish `.satfinite` from `.sat`. For PTX FP4/FP6 pair conversion with `.satfinite`, NaN becomes positive maximum normal. FP8 E4M3/E5M2 preserve a NaN class. Scalar `fma.sat.f32` clamps to [0,1] and flushes NaN to +0. Explicitly count any nonfinite input before conversion if downstream validation needs to notice it.
5. For TF32, retain FP32 storage and use the PTX `cvt.rna.tf32.f32` path or the CUDA WMMA `__float_to_tf32` helper for its interface. A rounded TF32 operand has reduced significand precision. Bit truncation can disagree at ties. Treat the internal representation as implementation-defined.

## Separate encoding loss from execution error

Keep three references. First compute a wide-precision result from original inputs. Next decode the actual bytes and scales into double and compute the same result. Finally compare the hardware output against the second reference after accounting for epilogue conversion. Report absolute error at cancellation, scaled error using `Σ|a[k] b[k]| + |c|`, signed bias, saturation counts and nonfinite classifications. Handle an all-zero denominator separately.

[Warp MMA precision rules](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) leave summation order, rounding and subnormal treatment unspecified for the low-precision floating paths. FP32 destinations do not guarantee equality with a serial loop of IEEE FP32 FMAs. Use integral powers of two for exact mapping tests. Then add mixed-sign cancellation, one large outlier, every rounding midpoint and its immediate neighbors, smallest normals and subnormals, ±0, NaN, infinities, extreme scales and K tails. Repeat with split K and different tile orders. Compare fast-math and default builds with identical input bytes.
