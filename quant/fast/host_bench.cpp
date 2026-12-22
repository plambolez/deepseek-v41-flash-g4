// Standalone CPU benchmark. See zen5.md for the paired, rotating layer test.
// The original replay and prefetch sweep still build as in README.md.
#ifdef FASTMX_DOT_HEADER
// Build each kernel alone. Additional instantiations (e.g. the prefetch
// sweep) can change GCC's inlining and register allocation even in an A/A.
// Compile twice with -Dfastmx=original and -Dfastmx=candidate.
#include FASTMX_DOT_HEADER
namespace fastmx {
auto bench_gu = &host_gu;
auto bench_down = &host_down;
}
#else
#include "../../basalt/src/fmx/host_dot.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <omp.h>
#include <random>
#include <string>
#include <utility>
#ifdef FASTMX_PAIRED
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace cpu = basalt::kernels::cpu;
using namespace fastmx;
using namespace fastmx::host;
constexpr int count = 12, tokens = 8, outputs = F + N, repeat = 9;
struct Q8 {
    uint16_t scale;
    int8_t v[32];
};
static_assert(sizeof(Q8) == 34);

void quant(const float* x, Q8* q, int n) {
    for (int i = 0; i < n; i += 32, ++q) {
        float hi = 0;
        for (int j = 0; j < 32; ++j) hi = std::max(hi, std::abs(x[i + j]));
        q->scale = _cvtss_sh(hi / 127.f, _MM_FROUND_TO_NEAREST_INT);
        for (int j = 0; j < 32; ++j) q->v[j] = hi ? std::nearbyint(x[i + j] * (127.f / hi)) : 0;
    }
}

struct Sample {
    std::vector<uint8_t> native;
    std::vector<uint8_t> packed;
    alignas(64) Q8 x[tokens][N / 32], h[tokens][F / 32];
    alignas(64) float ref[tokens][outputs], result[tokens][outputs];
    cpu::SwiGlu glu;
    const uint8_t* slot = nullptr;
    const uint8_t* src() const {
        if (slot) return slot;
        auto ptr = reinterpret_cast<uintptr_t>(packed.data());
        return packed.data() + ((-ptr) & 63);
    }
    void read(std::ifstream& f, int index, bool layer = false) {
        int32_t info[3];
        float a[N];
        native.resize(native_bytes);
        if (layer) {
            // Same input across experts within a layer. The native down
            // operand is computed independently for every expert and token.
            std::mt19937 rng(1214 + index / count);
            for (float& v : a) v = (int(rng() >> 16) - 32768) / 32768.f;
            f.seekg(std::streamoff((index * 37 + 17) % 384) * native_bytes);
        } else if (!f.read(reinterpret_cast<char*>(info), sizeof(info)) ||
                   !f.read(reinterpret_cast<char*>(a), sizeof(a)) ||
                   info[1] < 0 || info[1] >= 40 || info[2] < 0 || info[2] >= 384) {
            throw std::runtime_error("invalid sample");
        }
        if (!f.read(reinterpret_cast<char*>(native.data()), native.size()))
            throw std::runtime_error("short expert");
        auto b = std::getenv("FASTMX_DENSE") ? host_pack_dense(native.data(), native.size()) :
                                              host_pack(native.data(), native.size());
        if (!host_valid(b.data(), b.size())) throw std::runtime_error("invalid pack");
        packed.resize(b.size() + 63);
        std::memcpy(const_cast<uint8_t*>(src()), b.data(), b.size());
        glu.limit = index % 2 ? 10.f : 0.f;
        for (int t = 0; t < tokens; ++t) {
            quant(a, x[t], N);
            std::rotate(a, a + 37, a + N);
            const void* act = x[t];
            float* dst = ref[t];
            cpu::mxfp4_512_gu_rows(native.data(), N / 32 * 17, matrix * 17, N, glu, &act, 1, &dst, 0, F);
            quant(dst, h[t], F);
            act = h[t];
            dst += F;
            cpu::mxfp4_512_down_rows(native.data() + 2 * matrix * 17, F / 32 * 17, F, &act, 1, &dst, 0, N);
        }
    }

    void check(int nt) {
        if (std::memcmp(ref, result, nt * sizeof(ref[0]))) {
            for (int t = 0; t < nt; ++t)
                for (int j = 0; j < outputs; ++j)
                    if (std::memcmp(ref[t] + j, result[t] + j, 4))
                        throw std::runtime_error("dot differs at row " + std::to_string(j) +
                            " token " + std::to_string(t));
        }
        std::memset(result, 0, sizeof(result));
    }

    void edge_cases() {
        // Odd row boundaries and multi-token splits. Supply -128 explicitly
        // to test the branch outside the usual Q8 quantization range.
        auto old = x[0][0].v[0];
        x[0][0].v[0] = -128;
        for (int n = 1; n <= tokens; ++n) {
            const void* a[tokens];
            float left[tokens][F]{}, right[tokens][F]{};
            float *l[tokens], *r[tokens];
            for (int t = 0; t < n; ++t) {
                a[t] = x[t];
                l[t] = left[t];
                r[t] = right[t];
            }
            cpu::mxfp4_512_gu_rows(native.data(), N / 32 * 17, matrix * 17, N, glu, a, n, l, 13, 37);
            host_gu(src(), glu, a, n, r, 13, 37);
            if (std::memcmp(left, right, sizeof(left))) throw std::runtime_error("gate/up edge mismatch");
            cpu::mxfp4_512_down_rows(native.data() + matrix * 34, F / 32 * 17, F, a, n, l, 3, 35);
            host_down(src(), a, n, r, 3, 35);
            if (std::memcmp(left, right, sizeof(left))) throw std::runtime_error("down edge mismatch");
        }
        x[0][0].v[0] = old;
    }
};

enum Kind { native, compact, read_lines, restore };

template <Kind kind, int PF=0, int step=2>
double benchmark(Sample* samples, int threads, int nt, uint8_t* dst) {
    constexpr int per_sample = gu_groups + N / rows;
    auto start = omp_get_wtime();
#pragma omp parallel num_threads(threads)
    {
        if (omp_get_num_threads() != threads) std::abort();
#pragma omp for schedule(static, 8)
        for (int job = 0; job < count * per_sample; ++job) {
            int idx = job / per_sample, g = job % per_sample;
            auto& s = samples[idx];
            bool down = g >= gu_groups;
            int first = (g - (down ? gu_groups : 0)) * rows;
            if constexpr (kind == native || kind == compact) {
                const void* act[tokens];
                float* out[tokens];
                for (int t = 0; t < nt; ++t) {
                    act[t] = down ? s.h[t] : s.x[t];
                    out[t] = s.result[t] + (down ? F : 0);
                }
                if constexpr (kind == native) {
                    if (down) cpu::mxfp4_512_down_rows(s.native.data() + 34 * matrix, F / 32 * 17, F,
                                                        act, nt, out, first, first + rows);
                    else cpu::mxfp4_512_gu_rows(s.native.data(), N / 32 * 17, 17 * matrix, N, s.glu,
                                                act, nt, out, first, first + rows);
                } else if constexpr (PF != 0 || step != 2) {
                    if (nt != 1) std::abort();
                    if (down) host::batch<false, 1, PF, step>(s.src(), s.glu, act, out, first, first + rows);
                    else host::batch<true, 1, PF, step>(s.src(), s.glu, act, out, first, first + rows);
                } else {
                    if (down) host_down(s.src(), act, nt, out, first, first + rows);
                    else host_gu(s.src(), s.glu, act, nt, out, first, first + rows);
                }
            } else {
                for (int role = down ? 2 : 0; role < (down ? 3 : 2); ++role) {
                    int n = down ? F : N;
                    int begin = role * matrix + first * n / 32, len = rows * n / 32;
                    if constexpr (kind == read_lines) {
                        auto p = s.native.data() + begin * 17;
                        for (int j = 0; j < len * 17; j += 64) {
                            auto x = _mm512_loadu_si512(p + j);
                            asm volatile("" : : "v"(x) : "memory");
                        }
                    } else host_unpack_rows(s.src(), dst + idx * native_bytes, begin, len);
                }
            }
        }
    }
    auto elapsed = (omp_get_wtime() - start) * 1000;
    if constexpr (kind == native || kind == compact)
        for (int i = 0; i < count; ++i) samples[i].check(nt);
    if constexpr (kind == restore)
        for (int i = 0; i < count; ++i)
            if (std::memcmp(dst + i * native_bytes, samples[i].native.data(), native_bytes))
                throw std::runtime_error("restoration mismatch");
    return elapsed;
}

#ifdef FASTMX_PAIRED
namespace original {
extern decltype(&fastmx::host_gu) bench_gu;
extern decltype(&fastmx::host_down) bench_down;
}
namespace candidate {
extern decltype(&fastmx::host_gu) bench_gu;
extern decltype(&fastmx::host_down) bench_down;
}

struct Task {
    int expert, first, last;
    bool down;
};

// Match ExpertPool::split_multi_batch and part_row for MXFP4. The pool
// budgets one extra participant for the host. The last tasks are shorter.
std::vector<Task> layer_tasks(int experts, int workers) {
    std::vector<Task> jobs;
    int team = workers + 1;
    for (bool down : {false, true}) {
        int parts = std::max(1, int(std::lround((down ? 4. : 8.) * team / experts)));
        int tail = std::min(team, parts / 2), head = parts - tail;
        auto boundary = [&](int p) {
            int units = 4 * std::min(p, head) + std::max(0, p - head);
            return (down ? N : F) * units / (4 * head + tail);
        };
        for (int e = 0; e < experts; ++e)
            for (int p = 0; p < parts; ++p)
                jobs.push_back({e, boundary(p), boundary(p + 1), down});
    }
    return jobs;
}

double layer(Sample* data, int threads, int nt, const std::vector<Task>& jobs, bool before) {
    auto dn = before ? original::bench_down : candidate::bench_down;
    auto gu = before ? original::bench_gu : candidate::bench_gu;
    auto start = omp_get_wtime();
    // Both phases consume the same prequantized operands. Measure the dots
    // and team overhead in isolation from quantization and GPU submission.
#pragma omp parallel for num_threads(threads) schedule(runtime)
    for (size_t j = 0; j < jobs.size(); ++j) {
        auto [e, first, last, down] = jobs[j];
        auto& s = data[e];
        const void* act[tokens];
        float* out[tokens];
        for (int t = 0; t < nt; ++t) {
            act[t] = down ? s.h[t] : s.x[t];
            out[t] = s.result[t] + (down ? F : 0);
        }
        if (down) dn(s.src(), act, nt, out, first, last);
        else gu(s.src(), s.glu, act, nt, out, first, last);
    }
    return (omp_get_wtime() - start) * 1e6;
}

// Optional mapped copies model the size and alignment of the resident
// compact tier. Only use on a dedicated Linux guest with sufficient RAM.
struct Slab {
    static constexpr size_t bytes = size_t(86) << 30;
    uint8_t* base = nullptr;
    size_t stride = 0, copies = 0;
    Slab(const Slab&) = delete;
    Slab& operator=(const Slab&) = delete;

    Slab(Sample* samples, int ring, int threads, int page_kib) {
        if (!page_kib) return;
        if (page_kib != 4 && page_kib != 2048) throw std::invalid_argument("page size must be 4 or 2048 KiB");
        if (sysconf(_SC_AVPHYS_PAGES) * sysconf(_SC_PAGESIZE) < long(bytes + (8ull << 30)))
            throw std::runtime_error("insufficient free memory for the 86 GiB slab");
        for (int i = 0; i < ring; ++i) stride = std::max(stride, host_size(samples[i].src()));
        stride = (stride + 255) & ~size_t(255);
        copies = bytes / (ring * stride);
        auto t0 = omp_get_wtime();
        base = static_cast<uint8_t*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (base == MAP_FAILED) throw std::runtime_error("slab mmap failed");
        if (madvise(base, bytes, page_kib == 2048 ? MADV_HUGEPAGE : MADV_NOHUGEPAGE)) {
            munmap(base, bytes);
            throw std::runtime_error("slab madvise failed");
        }
#pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t j = 0; j < ring * copies; ++j) {
            auto* p = samples[j % ring].src();
            std::memcpy(base + j * stride, p, host_size(p));
        }
        size_t used = ring * copies * stride;
        std::memset(base + used, 0, bytes - used);
        std::ifstream smaps("/proc/self/smaps_rollup");
        std::string line;
        while (std::getline(smaps, line))
            if (line.starts_with("AnonHugePages:"))
                std::fprintf(stderr, "%d KiB policy, %.3f s first touch, process %s\n",
                             page_kib, omp_get_wtime() - t0, line.c_str());
    }

    void select(Sample* samples, int ring, size_t pass) const {
        if (!base) return;
        for (int i = 0; i < ring; ++i)
            samples[i].slot = base + (((pass + 37 * i) % copies) * ring + i) * stride;
    }

    ~Slab() { if (base) munmap(base, bytes); }
};

int paired(const std::string& dir, int threads, int pairs, int page_kib) {
    if (threads < 1 || threads > omp_get_num_procs() || pairs < 2 || std::getenv("FASTMX_DENSE"))
        throw std::invalid_argument("expected valid thread count, at least two pairs and compact weights");
    omp_set_dynamic(0);
#pragma omp parallel num_threads(threads)
    {
        if (omp_get_num_threads() != threads) std::abort();
    }
    // A pass touches ~408 MiB, even with one expert per call. Never give B
    // the same hot expert that A just read. Every call is checked untimed.
    constexpr int ring = 2 * count;
    auto samples = std::make_unique<Sample[]>(ring);
    size_t bytes = 0;
    for (int l = 0; l < 2; ++l) {
        std::ifstream in(dir + (l ? "/01" : "/00"), std::ios::binary);
        for (int j = 0; j < count; ++j) {
            int i = l * count + j;
            samples[i].read(in, i, true);
            samples[i].edge_cases();
            bytes += host_size(samples[i].src());
        }
    }
    Slab slab(samples.get(), ring, threads, page_kib);
    size_t pass = 0;
    std::vector<std::pair<int, int>> shapes;
    for (int nt = 1; nt <= tokens; ++nt)
        for (int experts : {1, 2, 3, 4, 6, 12}) shapes.emplace_back(nt, experts);
    // Distribute each shape across the run as available bandwidth varies.
    std::mt19937 rng(1214);
    for (int r = -1; r < pairs; ++r) {
        std::shuffle(shapes.begin(), shapes.end(), rng);
        for (auto [nt, experts] : shapes) {
            auto jobs = layer_tasks(experts, threads);
            slab.select(samples.get(), ring, pass++);
            for (int k = 0; k < 2; ++k) {
                bool before = (k == (r & 1));
                double us[ring];
                for (int i = 0; i < ring; i += experts) {
                    auto* data = samples.get() + i;
                    us[i] = layer(data, threads, nt, jobs, before);
                    for (int e = 0; e < experts; ++e) data[e].check(nt);
                }
                if (r < 0) continue;
                std::printf("{\"threads\":%d,\"nt\":%d,\"experts\":%d,\"pair\":%d,\"order\":%d,"
                            "\"mode\":\"%s\",\"pass_bytes\":%zu,\"page_kib\":%d,\"call_us\":[",
                            threads, nt, experts, r, k, before ? "baseline" : "candidate", bytes, page_kib);
                for (int i = 0; i < ring; i += experts) std::printf("%s%.3f", i ? "," : "", us[i]);
                std::puts("]}");
            }
            std::fflush(stdout);
        }
    }
    return 0;
}
#endif

int main(int argc, char** argv) {
#ifdef FASTMX_PAIRED
    if (argc >= 2 && std::string(argv[1]) == "--layers") {
        if (argc != 5 && argc != 6)
            throw std::invalid_argument("host_bench --layers DIR THREADS PAIRS [4|2048]");
        return paired(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), argc == 6 ? std::stoi(argv[5]) : 0);
    }
#endif
    if (argc < 3) throw std::runtime_error("host_bench replay.bin THREADS ...");
    auto samples = std::make_unique<Sample[]>(count);
    size_t total_bytes = 0;
    std::ifstream in(argv[1], std::ios::binary);
    for (int i = 0; i < count; ++i) {
        samples[i].read(in, i);
        samples[i].edge_cases();
        total_bytes += host_size(samples[i].src());
    }
    if (in.peek() != EOF) throw std::runtime_error("bad sample length");
    auto dst = std::make_unique<uint8_t[]>(count * native_bytes);
    if (std::getenv("FASTMX_SWEEP")) {
        constexpr auto modes = std::array{benchmark<native>, benchmark<compact, 0, 0>, benchmark<compact, 4>,
            benchmark<compact, 12>, benchmark<compact, 24>, benchmark<compact, -12>,
            benchmark<compact, 0, 4>, benchmark<compact, 4, 4>, benchmark<compact, 12, 4>,
            benchmark<compact, 24, 4>, benchmark<compact, -12, 4>};
        const char* names[] = {"native", "compact", "pf4", "pf12", "pf24", "nta12", "four",
                               "four_pf4", "four_pf12", "four_pf24", "four_nta12"};
        constexpr int nmodes = int(modes.size());
        for (int t = 2; t < argc; ++t) {
            int threads = std::stoi(argv[t]);
            if (threads <= 0 || threads > omp_get_num_procs()) throw std::invalid_argument("thread count");
            std::array<double, repeat> timing[nmodes];
            for (int r = -1; r < repeat; ++r)
                for (int i = 0; i < nmodes; ++i) {
                    int m = ((r % 2 ? nmodes - 1 - i : i) + (r + 1) * 3) % nmodes;
                    double ms = modes[m](samples.get(), threads, 1, dst.get());
                    if (r >= 0) timing[m][r] = ms;
                }
            for (int m = 0; m < nmodes; ++m) {
                auto sorted = timing[m];
                std::sort(sorted.begin(), sorted.end());
                double ms = sorted[repeat / 2];
                std::printf("{\"threads\":%d,\"mode\":\"%s\",\"median_ms\":%.6f,\"equiv_GB_s\":%.3f,\"ms\":[",
                            threads, names[m], ms, count * native_bytes / ms / 1e6);
                for (int j = 0; j < repeat; ++j) std::printf("%s%.6f", j ? "," : "", timing[m][j]);
                std::puts("]}");
            }
            std::fflush(stdout);
        }
        return 0;
    }
    constexpr auto modes = std::array{benchmark<native>, benchmark<compact>, benchmark<read_lines>, benchmark<restore>};
    const char* names[] = {"native", std::getenv("FASTMX_DENSE") ? "dense" : "compact", "read_lines", "restore"};
    for (int t = 2; t < argc; ++t) {
        int threads = std::stoi(argv[t]);
        if (threads <= 0 || threads > omp_get_num_procs()) throw std::invalid_argument("thread count");
        for (int nt = 1; nt <= tokens; ++nt) {
            int n = nt == 1 ? 4 : 2;
            std::array<double, repeat> timing[4];
            for (int r = -1; r < repeat; ++r)
                for (int i = 0; i < n; ++i) {
                    int m = r % 2 ? n - 1 - i : i;
                    double ms = modes[m](samples.get(), threads, nt, dst.get());
                    if (r >= 0) timing[m][r] = ms;
                }
            for (int m = 0; m < n; ++m) {
                auto sorted = timing[m];
                std::sort(sorted.begin(), sorted.end());
                double ms = sorted[repeat / 2];
                std::printf("{\"threads\":%d,\"nt\":%d,\"mode\":\"%s\",\"bytes\":%zu,\"median_ms\":%.6f,"
                            "\"equiv_GB_s\":%.3f,\"ms\":[", threads, nt, names[m], total_bytes, ms,
                            count * native_bytes / ms / 1e6);
                for (int j = 0; j < repeat; ++j) std::printf("%s%.6f", j ? "," : "", timing[m][j]);
                std::puts("]}");
            }
            std::fflush(stdout);
        }
    }
}
#endif // FASTMX_DOT_HEADER
