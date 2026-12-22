// Offline GPU probe using the small, private sample from longctx.py sample.
// Compare against Basalt's native grouped expert, including Q8_1 and SwiGLU.
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "fmx/device.hpp"
#include "fmx/fused.hpp"
#include "fmx/gpu.hpp"
#include "fmx/host.hpp"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace {
namespace k = basalt::kernels;
using namespace fastmx;
constexpr int N = 5120, F = 2304, windows = 16, entries = 6 * windows;
void check(cudaError_t v) {
    if (v != cudaSuccess) throw std::runtime_error(cudaGetErrorString(v));
}
struct Buffers {
    std::vector<void*> allocations;
    template<class T> T* alloc(size_t n) {
        void* p;
        check(cudaMalloc(&p, sizeof(T) * n));
        allocations.push_back(p);
        return static_cast<T*>(p);
    }
    ~Buffers() { for (auto p : allocations) cudaFree(p); }
};
struct Plan {
    unsigned long long ptr[8];
    int32_t start[9], ng, token[entries], dst[entries];
};

template<class Work> float timing(Work work) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) work();
    check(cudaEventRecord(a));
    for (int i = 0; i < 40; ++i) work();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    return ms * 1000 / 40;
}

void run(const std::string& path, bool bench) {
    Buffers mem;
    Tables tables{};
    std::ifstream in(path + "/fmx/tables.bin", std::ios::binary);
    require(bool(in.read(reinterpret_cast<char*>(&tables), sizeof(tables))));
    init_dots(tables);
    gpu_init((path + "/fmx").c_str());
    const uint8_t* src[8]{};
    const bool merge = std::ifstream(path + "/fmx/zeros-merged").good();
    auto* native = mem.alloc<uint8_t>(8 * bytes);
    std::vector<uint8_t> original(bytes);
    std::ifstream replay(path + "/replay.bin", std::ios::binary);
    for (int i = 0; i < 8; ++i) {
        replay.seekg((bytes + 20492) * (1 + i + i / 2) + 20492);
        require(bool(replay.read(reinterpret_cast<char*>(original.data()), bytes)));
        std::ifstream pkt(path + "/fmx/" + std::to_string(i), std::ios::binary | std::ios::ate);
        require(pkt && pkt.tellg() > 0);
        std::vector<uint8_t> v(pkt.tellg());
        pkt.seekg(0);
        require(bool(pkt.read(reinterpret_cast<char*>(v.data()), v.size())));
        gpu_verify(v.data(), v.size(), tables, original.data(), merge);
        Header header;
        std::memcpy(&header, v.data(), sizeof(header));
        auto* p = mem.alloc<uint8_t>(header.end);
        check(cudaMemcpy(p, v.data(), header.end, cudaMemcpyHostToDevice));
        check(cudaMemcpy(native + i * bytes, original.data(), bytes, cudaMemcpyHostToDevice));
        src[i] = p;
    }
    std::mt19937 rng(7171);
    std::vector<float> x(N * windows);
    for (auto& f : x) f = (int(rng() % 10001) - 5000) * (1.f / 997.f);
    auto* dx = mem.alloc<float>(x.size());
    auto* xq = mem.alloc<uint8_t>(x.size() / 32 * 36);
    check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    k::quantize_q8_1_rows(dx, windows, N, xq, nullptr);
    auto L = k::native_expert_layout(39, 39, N, F);
    auto* scratch = mem.alloc<uint8_t>(k::native_expert_scratch_bytes(entries, F));
    auto* y = mem.alloc<float>(entries * N);
    auto* dp = mem.alloc<Plan>(1);
    std::vector<float> ref(entries * N), got(ref.size());
    // The spill path must behave like CPU Q8_0, even on a different
    // processor. Feed the original (including both zero signs) codes.
    auto compact = host_pack(original.data());
    require(host_valid(compact.data(), compact.size()));
    auto* cpu1 = mem.alloc<uint8_t>(compact.size());
    check(cudaMemcpy(cpu1, compact.data(), compact.size(), cudaMemcpyHostToDevice));
    std::string err;
    k::cpu::NativeFmt fmt;
    require(k::cpu::native_fmt(39, 39, N, F, fmt, err, 7.f));
    std::vector<uint8_t> act(max_columns * fmt.act_bytes), hidden(max_columns * fmt.h_bytes);
    std::vector<float> ff(max_columns * F);
    const void *xp[max_columns], *hp[max_columns];
    float *fp[max_columns], *yp[max_columns];
    for (int j = 0; j < max_columns; ++j) {
        auto* a = act.data() + j * fmt.act_bytes;
        k::cpu::native_quant_act(fmt, x.data() + j * N, a);
        xp[j] = a;
        fp[j] = ff.data() + j * F;
        yp[j] = ref.data() + j * N;
    }
    k::cpu::native_gu_rows(fmt, original.data(), xp, max_columns, fp, 0, F);
    for (int j = 0; j < max_columns; ++j) {
        auto* a = hidden.data() + j * fmt.h_bytes;
        k::cpu::native_quant_h(fmt, fp[j], a);
        hp[j] = a;
    }
    k::cpu::native_down_rows(fmt, original.data(), hp, max_columns, yp, 0, N);
    // Exercise every column specialization and the resident path
    // with more groups than a three-slot temporary spill can hold.
    for (int t = 1; t <= max_columns; ++t) {
        Groups plan{};
        int ne = 0;
        for (int j = 0; j < 6; ++j) {
            auto& g = plan.expert[j];
            g.paired = cpu1;
            g.first = ne;
            g.count = j == 0 ? t : std::min(t, j);
            for (int r = 0; r < g.count; ++r) {
                g.token[r] = (r + 3 * j) % t;
                g.dst[r] = 6 * r + j;
            }
            ne += g.count;
        }
        check(cudaMemset(y, 0xff, got.size() * sizeof(float)));
        compact_dots(plan, 6, ne, t, 7.f, dx, scratch, y, nullptr);
        check(cudaMemcpy(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int j = 0; j < 6; ++j) {
            const auto& g = plan.expert[j];
            for (int r = 0; r < g.count; ++r)
                for (int c = 0; c < N; ++c) {
                    const float val = got[g.dst[r] * N + c], expected = ref[g.token[r] * N + c];
                    if (!std::isfinite(val) || std::memcmp(&val, &expected, sizeof(float)) != 0) {
                        std::fprintf(stderr, "CPU1 differs tokens=%d row=%d col=%d native=%g gpu=%g\n",
                                     t, r, c, expected, val);
                        throw std::runtime_error("compact output differs from CPU");
                    }
                }
        }
    }
    std::puts("CPU1 GPU products matched native CPU for widths 1-8");
    auto check_plan = [&](int t, bool mixed) {
        const int ng = mixed ? 8 : t == 1 ? 1 : t == 2 ? 3 : t == 6 ? 8 : 6;
        Plan pl{};
        int order[8], ne = 0;
        for (int i = 0; i < ng; ++i) {
            order[i] = i;
            pl.ptr[i] = reinterpret_cast<unsigned long long>(native + i * bytes);
            pl.start[i] = ne;
            // Repeat the same packets alongside experts of other widths.
            // The widest expert need not be first or share the same tokens.
            const int count = mixed ? (i == 5 ? t : i == 2 ? 2 : 1) : (i % 2 ? 1 : t);
            for (int j = 0; j < count; ++j) {
                pl.token[ne] = (i + j) % t;
                pl.dst[ne] = (ne * 11 + 3) % entries;
                ++ne;
            }
        }
        pl.ng = ng;
        pl.start[ng] = ne;
        check(cudaMemcpy(dp, &pl, sizeof(pl), cudaMemcpyHostToDevice));
        auto reference = [&] {
            k::native_expert_grouped_clamped(L, 7.f, dp->ptr, dp->start, &dp->ng, dp->dst, dp->token,
                                            ng, ne, xq, scratch, y, nullptr);
        };
        auto fused = [&] {
            paired_plans(src, order, ng, pl.start, pl.token, pl.dst, [&](const Groups& plan, int n, int count) {
                paired_dots(plan, n, count, 7.f, xq, scratch, y, nullptr);
            });
        };
        const auto nbytes = ref.size() * sizeof(float);
        check(cudaMemset(y, 0, nbytes));
        reference();
        check(cudaMemcpy(ref.data(), y, nbytes, cudaMemcpyDeviceToHost));
        check(cudaMemset(y, 0, nbytes));
        fused();
        check(cudaMemcpy(got.data(), y, nbytes, cudaMemcpyDeviceToHost));
        float worst = 0;
        int changed = 0;
        for (size_t j = 0; j < got.size(); ++j) {
            require(std::isfinite(ref[j]) && std::isfinite(got[j]));
            if (std::memcmp(&ref[j], &got[j], sizeof(float)) == 0) continue;
            if (!changed) std::fprintf(stderr, "first difference row=%zu col=%zu native=%g fused=%g\n",
                                       j / N, j % N, ref[j], got[j]);
            ++changed;
            worst = std::max(worst, std::abs(got[j] - ref[j]));
        }
        std::printf("tokens=%d experts=%d entries=%d changed=%d max_abs=%g", t, ng, ne, changed, worst);
        if (mixed) std::printf(" mixed=1");
        if (bench) {
            float product = timing(reference);
            float base = timing([&] { gpu_unpack(src, native, ng, nullptr); reference(); });
            float test = timing(fused);
            std::printf(" native_us=%.2f restore_dot_us=%.2f fused_us=%.2f", product, base, test);
        }
        std::puts("");
        std::fflush(stdout);
        if (changed) throw std::runtime_error("fused output differs from native");
    };
    for (int t = 1; t <= windows; ++t) check_plan(t, false);
    for (int t = 2; t <= max_columns; ++t) check_plan(t, true);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--bench"))) return 2;
    run(argv[1], argc == 3);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
