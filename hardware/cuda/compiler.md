# From source to the instructions on SM 120

## What we actually compiled

**Offline experiment, 2026-12-20.** Ubuntu Linux AArch64 build VM, GCC 13.3.0, NVIDIA [CUDA 13.0 Update 2 redistributables](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.2.json) for Linux SBSA, nvcc V13.0.88, CUDA 13.0 cuobjdump. No GPU or installed GPU driver required. Linux x86-64 G4 needs a fresh host build. These are compiler observations for identical target architectures, with **no** inference of device timing, numerical correctness on silicon or sustained performance. No pack or placement involved.

In the hardware directory, run `make -B inspect`. See the [build rules](../Makefile), [disassembly inputs](../probes/isa.cu), [MXFP4 kernel](../arithmetic/mma_sm120.cu) and [FMA chains](../probes/fma.cu). We used `-std=c++17 -O3 -lineinfo` and the explicit targets in that Makefile. For the unpacked CUDA redistributables we supplied `NVLIBS=-L/tmp/cuda/lib` where libcudart_static and libcudadevrt were extracted. The normal toolkit installation should already find them.

| Input, one PTX operation unless specified | Observed SASS with these inputs | Why this matters |
|---|---|---|
| `dot8` m8n8k16 signed INT8 | One `IMMA.16816.S8.S8` | Even the logical tile shape can differ from the opcode name. |
| `dot4` m8n8k32 signed INT4 | A subroutine with two `IMMA.16816.S8.S8` sites plus conversion and integer work | Using half the storage did not halve the multiply instruction count. Recheck other shapes separately. |
| `bits` m8n8k128 XOR + popcount | A call to a helper that calls another helper twice. The latter contains four `IMMA.16832.U8.U8` sites, `MOVM.U4TO8.M832`, shifts and logic | Static grep counts miss repeated execution. Walk the calls after the kernel's EXIT. |
| `fp64` m8n8k4 | One `DMMA.8x8x4` | Resolves a code-generation question left open by [product tables](../gpu/README.md). Nothing here establishes a datacenter-class FP64 rate. |
| `fma.rn.f32x2` on uniform kernel arguments, then varying per-lane loads | Two `UFFMA` in `pair`, two `FFMA` in `varying` | Same PTX, different register classes. No single paired machine instruction in either test. |
| `dot` block-scaled E2M1 × E2M1 with UE8M0 at K=64 | `OMMA.SF.16864.F32.E2M1.E2M1.E8` on both explicit 120a and 120f. 22 registers per thread, zero reported spills | Direct evidence for this exact FP4 form. Compare [lane mapping](../arithmetic/fragments.md) and library support separately. |
| `chains<1,2,4,8>` | 64 static FFMA instructions in each loop body | Establishes equal nominal work for the dependency experiment. |
| `walk` in [gpu.cu](../probes/gpu.cu) | Repeated `LDG.E` with address dependencies and a remainder path | Loop unrolling changes branch overhead, while every next address still needs the previous value. |

The ISA cubin is inspection-only. Replicated operands keep the examples small. Inspect again with lane-varying input fragments, full useful output tiles and the intended caller. For the FP4 and transfer probes a compilation pass leaves the runtime checks pending.

## Select the right target deliberately

NVIDIA distinguishes the virtual target of the device front end from the real target assembled by ptxas. See [NVCC 13.0.2 §§4–5](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-compiler-driver-nvcc/index.html) and [CUDA architecture and family tables](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#feature-availability).

| Target | Policy for this machine |
|---|---|
| `compute_120 → sm_120` | Ordinary CC 12.0 features. Use as the baseline. CUDA [12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-compiler-driver-nvcc/index.html) lists 120 and 120a. |
| `compute_120f → sm_120f` | Features shared in the family starting at 12.0 including 12.1. Check toolchain version and instruction-specific target notes. |
| `compute_120a → sm_120a` | Architecture-specific features for 12.0. Keep code requiring these features out of baseline passes. No portability promise to 12.1. |
| `compute_120` PTX in a fatbin | Driver compilation fallback for compatible GPUs, subject to PTX version support. It must itself implement a valid baseline path. |

**Reproduced trap.** `nvcc -arch=sm_120a` on the unguarded one-warp probe also creates a baseline virtual pass. It failed with a ptxas diagnostic that block scaling requires a different target than `sm_120`. `nvcc --dryrun` showed two device front-end passes, both with `__CUDA_ARCH__=1200`. Only the specialized one had `__CUDA_ARCH_SPECIFIC__=1200`. Both explicit target builds succeeded independently.

```sh
for suffix in 120a 120f; do
  nvcc -std=c++17 -O3 -lineinfo -Xptxas=-v \
    -gencode=arch=compute_$suffix,code=sm_$suffix \
    arithmetic/mma_sm120.cu -o "build/mma-$suffix"
  cuobjdump --dump-sass "build/mma-$suffix" | grep MMA
done
```

Either keep a dedicated translation unit like this or gate the instruction with the appropriate documented feature macros and supply a **functional** fallback. Do not have a fallback silently return zero. In templates ensure that overloads and code compiled into different objects remain ABI compatible. For baseline fatbins use explicit `-gencode=arch=compute_120,code=sm_120` and a separate `-gencode=arch=compute_120,code=compute_120` when PTX is intended. `-arch=native` depends on visible build devices. It is a poor choice for reproducible packaging on a machine without that GPU.

`nvcc --version` reports the compiler. `nvidia-smi` identifies the loaded driver and its advertised CUDA support. `cudaRuntimeGetVersion` identifies the runtime used by the process. CUDA 13.x [minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) starts at R580, with feature and JIT restrictions. A driver that runs a supplied cubin may reject newer PTX. In separate processes use `CUDA_DISABLE_PTX_JIT=1` to expose missing native images and `CUDA_FORCE_PTX_JIT=1` to check an intentionally shipped PTX fallback. A cubin-only build is expected to fail the second test. Check libraries too. Record module load, JIT cache state and first invocation separately. See [environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html).

## Find the transformation responsible

1. Save the exact command, compiler search paths, host compiler, included CUDA/CCCL headers and library versions. Use `nvcc --dryrun` to see tool selection and `--keep --keep-dir` in a fresh directory to examine intermediates. Rebuild whenever the flags change. Use `-lineinfo` for optimized source correlation. Device debug `-G` changes the optimizer.
2. Inspect [inline PTX](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html). Use `h/r/l` for 16/32/64-bit integer registers, `f/d` for scalar float/double. Use `+` for an input that is overwritten or a predicated output retaining its old value. Scope temporary PTX registers inside braces. Pointers passed into inline asm are generic. Convert to the right state space, e.g. `__cvta_generic_to_shared` for a shared offset. `asm volatile` preserves an operation. A `"memory"` clobber tells the compiler about hidden memory effects. Neither constructs a device synchronization protocol.
3. Compare PTX with final SASS including linked device functions. [cuobjdump and nvdisasm](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) serve different inputs. Use `cuobjdump --list-elf`, `--dump-resource-usage`, `--dump-ptx` and `--dump-sass` on the executable or library actually loaded. Run `nvdisasm -g build/isa.cubin` and `nvdisasm -plr build/isa.cubin` separately. CUDA 13.0 ignored line information when both flags were combined. Look through call targets, branch predicates, discarded outputs and epilogue traffic. Static code size can grow while dynamic instructions fall.
4. For separate device objects, compare whole-program inlining, `-rdc=true` with device link, and device LTO with `-dlto` at **both** compile and link. Keep targets and toolkit matched. Missing LTO IR limits optimization across calls. Capture the final linked resource usage. Unrolling and `__forceinline__` can enlarge code and extend live ranges. `__restrict__` on truly disjoint access paths can enable reuse at the cost of more registers. Violating the promise can corrupt results.
5. For [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html), include expanded sources, header contents, options, real or virtual target, library versions and linker inputs in the cache key. Register template name expressions before compile, save the log even on success, retrieve lowered names before destroying the program. Request CUBIN for a real target or PTX for later driver JIT. Time compilation, module load and execution separately. For [LLVM NVPTX](https://llvm.org/docs/NVPTXUsage.html), record LLVM revision, target CPU, PTX feature level, libdevice and ptxas version. Check both the LLVM IR address spaces and PTX. A backend knowing an SM number does not establish intrinsic coverage.
6. Control numerical changes. `--use_fast_math` enables flush-to-zero, reduced division/sqrt precision and FMA contraction and selects faster intrinsics for some functions. FMA contraction is already on by default in nvcc. Test these separately against a high-precision reference, with denormals, ties, NaNs, signed zero, cancellation and overflow. Report finite error distributions and exceptional-value mismatches.

### Resources competing with each other

`ptxas -v` gives allocated registers and static memory, stack frame and spill estimates. Local memory can come from dynamic arrays, address-taken locals, call frames or spills. Use source correlation and dynamic local traffic to distinguish them. Sweep block size, unroll, staging and launch bounds independently. `__launch_bounds__(T,B)` limits maximum threads and gives a minimum-residency goal to the compiler. It can allow *more* registers when below the chosen bound. Compare to `__maxnreg__` in a separate build, never on the same kernel. Consult [language extensions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html).

For a spill-heavy whole-program kernel test `asm volatile(".pragma \"enable_smem_spilling\";");` inside the kernel. [PTX 9.0 §12.3](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#pragma-strings-enable-smem-spilling) describes the exclusions including per-function compilation, dynamic shared allocation and setmaxnreg. Specify realistic launch bounds. Watch static shared bytes rise even if reported local spills vanish. Compare occupancy, shared bank pressure, L1 carveout and runtime. A 40 KiB tile plus 16 KiB of shared spills exceeds half the 100 KiB SM budget. Even before overhead the second block cannot fit.
