// CPU-only, no CUDA or full checkpoint. Keep the inputs and real routing
// sample outside Git. Separate the tile restore from the exact AVX-512 math.
#include "cache.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include <omp.h>
#include <numeric>
using namespace trial;
namespace kernel = basalt::kernels::cpu;

constexpr int count = 12;
struct Q8 {
    uint16_t scale;
    int8_t v[32];
};
static_assert(sizeof(Q8) == 34);
static void quant(const float* x, Q8* out, int n) {
    for (int i = 0; i < n; i += 32, ++out) {
        float hi = 0;
        for (int j = 0; j < 32; ++j) hi = std::max(hi, std::abs(x[i + j]));
        out->scale = _cvtss_sh(hi / 127.f, _MM_FROUND_TO_NEAREST_INT);
        for (int j = 0; j < 32; ++j) out->v[j] = hi ? std::round(x[i + j] * (127.f / hi)) : 0;
    }
}

struct Sample {
    std::vector<uint8_t> native;
    Encoded matrix[3];
    Q8 x[N / 32], h[F / 32];
    float reference[F + N], result[F + N];

    void read(std::istream& in) {
        int id[3];
        float f[N];
        native.resize(blob);
        if (!in.read((char*)id, sizeof(id)) || !in.read((char*)f, sizeof(f)) ||
            !in.read((char*)native.data(), blob) || id[1] < 0 || id[1] >= layers || id[2] < 0 || id[2] >= experts)
            std::abort();
        // Hold identical Q8 operands for every mode. This is a linear-kernel
        // replay, not an engine run. Use plain SwiGLU, no layer-specific cap.
        quant(f, x, N);
        const void* act = x;
        float* dst = reference;
        kernel::mxfp4_512_gu_rows(native.data(), N / 32 * 17, matrix_bytes, N, {}, &act, 1, &dst, 0, F);
        quant(reference, h, F);
        act = h;
        dst = reference + F;
        kernel::mxfp4_512_down_rows(native.data() + 2 * matrix_bytes, F / 32 * 17, F, &act, 1, &dst, 0, N);
    }
};
enum Mode { read_lines, copy_only, native_dot, copy_dot, scales, restore, restore_dot, modes };
constexpr const char* names[modes] = {"read_lines", "copy",    "native_dot", "copy_dot",
                                      "scales",     "restore", "restore_dot"};
constexpr int gu = groups(0), down = groups(2);

template <int mode> static inline void tile(Sample& s, const Model& model, int g) {
    alignas(64) uint8_t tmp[2 * 16 * N / 32 * 17];
    bool d = g >= gu;
    int j = d ? g - gu : g;
    int role = d ? 2 : 0, stride = size_per(role) * 17;
    auto* a = s.matrix + role;
    auto* p = s.native.data() + role * matrix_bytes + stride * j;
    const uint8_t* src = tmp;
    int up = stride;
    if constexpr (mode == native_dot) {
        src = p;
        up = matrix_bytes;
    } else
        for (int k = 0; k < (d ? 1 : 2); ++k) {
            auto* raw = p + k * matrix_bytes;
            auto* w = tmp + k * stride;
            if constexpr (mode == read_lines) {
                for (int i = 0; i < stride; i += 64) {
                    auto x = _mm512_loadu_si512(raw + i);
                    asm volatile("" : : "v"(x));
                }
            }
            if constexpr (mode == copy_only || mode == copy_dot) std::memcpy(w, raw, stride);
            if constexpr (mode == scales) a[k].restore(j, w);
            if constexpr (mode == restore || mode == restore_dot) a[k].decode(w, model, j);
            if constexpr (mode == copy_only || mode == restore || mode == scales)
                asm volatile("" : : "r"(w) : "memory");
        }
    if constexpr (mode == native_dot || mode == copy_dot || mode == restore_dot) {
        const void* act = d ? s.h : s.x;
        float* dst = s.result + (d ? F : 0) + 16 * j;
        if (d)
            kernel::mxfp4_512_down_rows(src, F / 32 * 17, F, &act, 1, &dst, 0, 16);
        else
            kernel::mxfp4_512_gu_rows(src, N / 32 * 17, up, N, {}, &act, 1, &dst, 0, 16);
    }
}

template <int m> double run(Sample* s, const Model& model, int nt) {
    double start = omp_get_wtime();
#pragma omp parallel num_threads(nt)
    {
        if (omp_get_num_threads() != nt) std::abort();
// Spread the two differently sized tile types evenly across workers.
#pragma omp for schedule(static, 4)
        for (int k = 0; k < count * (gu + down); ++k) tile<m>(s[k / (gu + down)], model, k % (gu + down));
    }
    double elapsed = omp_get_wtime() - start;
    if constexpr (m == native_dot || m == copy_dot || m == restore_dot) {
        for (int i = 0; i < count; ++i) {
            if (std::memcmp(s[i].result, s[i].reference, sizeof(s[i].reference))) std::abort();
            std::memset(s[i].result, 0, sizeof(s[i].result));
        }
    }
    return elapsed * 1000;
}

int main(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("replay SAMPLE CONTEXT_TABLES THREADS [THREADS...]");
    auto model = read_model(argv[2], false);
    auto s = std::make_unique<Sample[]>(count);
    std::ifstream in(argv[1], std::ios::binary);
    for (int i = 0; i < count; ++i) s[i].read(in);
    if (in.peek() != EOF) std::abort();
#pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < count * 3; ++k) {
        auto& sample = s[k / 3];
        auto* p = sample.native.data() + matrix_bytes * (k % 3);
        sample.matrix[k % 3].build(p, k % 3, model);
        sample.matrix[k % 3].verify(p, model, k % 3);
    }
    constexpr auto fns = std::array{run<read_lines>, run<copy_only>, run<native_dot>, run<copy_dot>,
                                    run<scales>,     run<restore>,   run<restore_dot>};
    for (int a = 3; a < argc; ++a) {
        int nt = std::stoi(argv[a]);
        if (nt < 1 || nt > omp_get_num_procs()) std::abort();
        for (int rep = -1; rep < 10; ++rep)
            for (int i = 0; i < modes; ++i) {
                int m = (rep + 1 + (rep % 2 ? modes - i : i)) % modes;
                double ms = fns[m](s.get(), model, nt);
                if (rep >= 0)
                    std::printf("{\"threads\":%d,\"rep\":%d,\"kernel\":\"%s\",\"ms\":%.7f}\n", nt, rep, names[m],
                                ms);
            }
        std::fflush(stdout);
    }
}
