# Follow an E2M1 tile from memory to a warp

## Four layouts to verify independently

**Specified.** Start with [PTX ISA §9.7.14.3](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-block-scaling) and the [warp MMA fragment tables](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-for-mma). The payload in global memory, scale tensor in global memory, shared-memory staging layout and per-lane registers each have a separate contract.

1. For a dense `M×N×K` operation, group contiguous K values in each row of A and column of B. Apply the corresponding A and B scale **inside** the K reduction. For block size V the mathematical result is `C[m,n] + Σ_j sa[m,j] sb[n,j] Σ_{k in block j} a[m,k] b[k,n]`. One scalar after the dot works only for constant products of scales.
2. [cuBLASLt 13.1 scale storage](https://docs.nvidia.com/cuda/archive/13.1.1/cublas/index.html#d-block-scaling-factors-layout) uses 128 outer rows by four consecutive scale bytes per row in each 512-byte tile. Outer index `r` means m for A, n for B. Inner scale index `j = floor(k/V)`. With `T = ceil(K/(4V))` tiles per row of tiles, derive the following zero-based byte offset using integer division for nonnegative coordinates.

   ```text
   tile = (r / 128) * T + j / 4
   offset = 512 * tile + 16 * (r % 32) + 4 * ((r % 128) / 32) + j % 4
   ```

   At T=2, (r,j) of (1,0), (32,0), (0,4), (128,0) give 16, 4, 512, 1024. Allocate `512 × ceil(outer/128) × T` bytes with at least 16-byte alignment, zero-fill unused positions, and do not transpose the scale layout when changing a matrix transpose flag. For C/D the inner axis becomes M. This address rule applies to the specified **library** layout. Inline PTX can load any global layout that produces the required registers.
3. For `kind::f8f6f4` and `kind::mxf8f6f4` the operand of the K=32 MMA uses byte containers. E2M1 code `x` must occupy bits 5:2, i.e. `(x & 15) << 2`. E3M2 or E2M3 occupies the low six bits. [CuTe's FP4 transform](https://github.com/NVIDIA/cutlass/blob/e406c186f510a15091cce01f782020ceb7ba8eb5/include/cute/atom/mma_traits_sm120.hpp#L211-L260) shifts low nibbles after `ldmatrix`. A shift across the whole 32-bit word works when every byte already has its upper bits cleared. For the packed K=64 paths `kind::mxf4` and `kind::mxf4nvf4` use two nibbles per byte directly.
4. For K=64 let `g = lane / 4` and `t = lane % 4`. The following mapping follows [CUTLASS 4.5.0 CuTe traits](https://github.com/NVIDIA/cutlass/blob/e406c186f510a15091cce01f782020ceb7ba8eb5/include/cute/atom/mma_traits_sm120.hpp#L134-L165) and [the inline assembly wrappers](https://github.com/NVIDIA/cutlass/blob/e406c186f510a15091cce01f782020ceb7ba8eb5/include/cute/arch/mma_sm120.hpp#L3105-L3235). Here `i=0…7` runs low nibble to high within a 32-bit register, `h=0,1` selects the lower or upper half of K, `r=0,1` selects a row half, and `p=0,1` selects one column.

| Per-lane register | Contents |
|---|---|
| A[2h+r] nibble i | A[g+8r, 32h+8t+i] |
| B[h] nibble i | B[32h+8t+i, g] |
| C or D[2r+p] | C or D[g+8r, 2t+p] in FP32 |
| Scale A with thread selector 0 | t=0 supplies row g and t=1 supplies row g+8 |
| Scale B with thread selector 0 | t=0 supplies column g |

Scale selectors `{byte-id, thread-id}` are unsigned 16-bit values while the operand holding the scale bytes is 32 bits. A selector of 1 for A picks threads 2 and 3 of the quad. B accepts a single thread index 0…3. For `1X` choose any byte. For `2X` choose byte 0 or 2 as the start of the pair. For `4X` use 0. Unselected lanes must still issue the same instruction. Predicate loads and outputs at ragged edges, zero-fill missing input elements and keep the full warp converged.

## Test one warp

[mma_sm120.cu](mma_sm120.cu) tests a packed E2M1 × E2M1 product with independently varying UE8M0 scales, signed integer-valued payloads and nonzero C. Products, sums and initial accumulators are exactly representable. It checks every output. It does not time the kernel or cover nonintegral values. Run these commands from this directory, choosing a fresh output directory.

```sh
out=$(mktemp -d)
c++ -x c++ -std=c++17 -O3 -Wall -Wextra mma_sm120.cu -o "$out/packer"
"$out/packer"
# Offline compilation and disassembly, CUDA 13.x toolchain
nvcc -std=c++17 -arch=compute_120a -O3 -lineinfo -ptx mma_sm120.cu -o "$out/tile.ptx"
nvcc -std=c++17 -gencode=arch=compute_120a,code=sm_120a -O3 -lineinfo -Xptxas=-v mma_sm120.cu -o "$out/tile"
cuobjdump --dump-sass "$out/tile" > "$out/tile.sass"
grep -E 'mma.sync|MMA' "$out/tile.ptx" "$out/tile.sass"
# Requires an SM 120 GPU
"$out/tile"
```

The C++ build round-trips the proposed lane mapping on the host. A pass cannot validate the hardware contract. The NVCC build additionally compares the warp result to independent scalar dot products. Inspect the machine sequence and any spills. For a stronger diagnostic, use a single active K coordinate in the inputs, sweep that coordinate through all 64 positions, then deliberately swap two scale bytes for only one row and verify precisely which outputs change. A common permutation of both operands along K within a scale block leaves a dot product unchanged, so use independently indexed inputs for layout debugging.
