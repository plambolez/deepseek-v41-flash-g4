// GCC/Clang, x86-64. The translation unit MUST be built for a baseline CPU.
// Each destination depends on its own previous value, all sources are 1.0f.
#include <chrono>
#include <cpuid.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

constexpr unsigned iterations = 1u << 20;
using Clock = std::chrono::steady_clock;

struct Caps {
    bool fma256, fma512;
};

static Caps identify() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return {};
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28);
    if ((c & required) != required) return {};
    unsigned lo, hi;
    asm volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const bool ymm = (lo & 6u) == 6u;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return {ymm, false};
    std::printf("# xcr0=%08x%08x leaf7_0_ebx=%08x ecx=%08x edx=%08x\n",
                hi, lo, b, c, d);
    return {ymm, (lo & 0xe6u) == 0xe6u && (b & (1u << 16)) != 0};
}

#define EACH1(op, reg) op(reg, 0)
#define EACH2(op, reg) EACH1(op, reg) op(reg, 1)
#define EACH4(op, reg) EACH2(op, reg) op(reg, 2) op(reg, 3)
#define EACH6(op, reg) EACH4(op, reg) op(reg, 4) op(reg, 5)
#define EACH8(op, reg) EACH6(op, reg) op(reg, 6) op(reg, 7)
#define EACH12(op, reg) EACH8(op, reg) op(reg, 8) op(reg, 9) op(reg, 10) op(reg, 11)
#define ZERO(reg, i) "vxorps %%" #reg #i ", %%" #reg #i ", %%" #reg #i "\n\t"
#define STEP(reg, i) "vfmadd231ps %%" #reg "14, %%" #reg "15, %%" #reg #i "\n\t"
#define SAVE(reg, i) "vmovups %%" #reg #i ", " #i "*64(%[buf])\n\t"

#define TEST(width, reg, attr, chains)                                           \
__attribute__((noinline, target(attr)))                                         \
static void bench##width##_##chains(int round) {                                \
    alignas(64) float out[12][16] = {};                                         \
    for (auto &x : out[0]) x = 1.0f;                                           \
    unsigned count = iterations;                                                 \
    auto start = Clock::now();                                                   \
    asm volatile("vmovups (%[buf]), %%" #reg "14\n\t"                           \
                 "vmovups (%[buf]), %%" #reg "15\n\t"                           \
                 EACH##chains(ZERO, reg)                                         \
                 ".p2align 5\n1:\n\t"                                           \
                 EACH##chains(STEP, reg)                                         \
                 "decl %[count]\n\tjnz 1b\n\t"                                   \
                 EACH##chains(SAVE, reg)                                         \
                 "vzeroupper\n\t"                                                \
                 : [count] "+&r"(count) : [buf] "r"(out)                         \
                 : "cc", "memory", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",     \
                   "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11",   \
                   "xmm14", "xmm15");                                            \
    const double ns = std::chrono::duration<double, std::nano>(                   \
        Clock::now() - start).count();                                           \
    for (int i = 0; i < chains; ++i)                                             \
        for (int j = 0; j < width / 32; ++j)                                     \
            if (out[i][j] != float(iterations)) std::abort();                     \
    if (round) std::printf("%d,%d,%d,%u,%.0f,%.6f,%.3f\n",                      \
        round, width, chains, iterations, ns, ns / (iterations * chains),         \
        double(iterations) * chains * (width / 32) * 2 / ns);                    \
}

#define BOTH(n) TEST(256, ymm, "avx,fma", n) TEST(512, zmm, "avx512f", n)
BOTH(1) BOTH(2) BOTH(4) BOTH(6) BOTH(8) BOTH(12)

int main() {
    auto caps = identify();
    if (!caps.fma256) {
        std::fputs("AVX/FMA or OS state unavailable\n", stderr);
        return 77;
    }
    if (!caps.fma512) std::fputs("skipping AVX-512F\n", stderr);
    std::puts("round,bits,chains,iterations,ns,ns_per_instruction,gflops");
#define RUN(n) do {                               \
    if (caps.fma512 && r % 2) bench512_##n(r);    \
    bench256_##n(r);                              \
    if (caps.fma512 && !(r % 2)) bench512_##n(r); \
} while (false)
    for (int r = 0; r <= 7; ++r) {
        RUN(1); RUN(2); RUN(4); RUN(6); RUN(8); RUN(12);
    }
}
