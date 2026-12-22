#include "../../basalt/src/fmx/host.hpp"
#include <cstdio>
#include <fstream>
#include <random>
#ifdef FASTMX_TEST_DOT
#include "../../basalt/src/fmx/host_dot.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#endif

using namespace fastmx;

void check(bool x) {
    if (!x) throw std::runtime_error("invalid host round trip");
}

void verify_mode(const std::vector<uint8_t>& x, bool dense) {
    auto b = dense ? host_pack_dense(x.data(), x.size()) : host_pack(x.data(), x.size());
    size_t n = b.size();
    check(host_size(b.data()) == n);
    check(host_valid(b.data(), n));
    check(!host_valid(b.data(), n - 1));
    check(!host_valid(b.data(), 3));
    b.resize(n + 255);
    check(host_valid(b.data(), b.size()));
    std::vector<uint8_t> y(x.size());
    host_unpack(b.data(), y.data());
    check(x == y);
    std::fill(y.begin(), y.end(), 0xaa);
    for (int i = host::total; i > 0;) {
        int count = std::min(i, 8192 + 12);
        i -= count;
        host_unpack_rows(b.data(), y.data(), i, count);
    }
    check(x == y);
    host::put32(b.data() + (dense ? host::dense_starts : host::starts) + 4, UINT32_MAX);
    check(!host_valid(b.data(), n));
}

void verify(const std::vector<uint8_t>& x) {
    verify_mode(x, false);
    verify_mode(x, true);
}

#ifdef FASTMX_TEST_DOT
// Keep quant/check portable. The opt-in x86 test links the independent
// native Basalt dot and also exercises the unaligned byte-oriented API.
void verify_dots(const std::vector<uint8_t>& x) {
    using namespace fastmx::host;
    namespace cpu = basalt::kernels::cpu;
    constexpr int max_nt = 13, bytes = N / 32 * 34;
    auto b = host_pack(x.data());
    b.insert(b.begin(), 0);
    auto* blob = b.data() + 1;
    check(host_valid(blob, b.size() - 1));
    alignas(64) uint8_t input[max_nt][bytes], unaligned[max_nt][bytes + 2];
    const void *a[max_nt], *u[max_nt];
    float *l[max_nt], *r[max_nt];
    std::vector<float> left(max_nt * N), right(max_nt * N);
    std::mt19937 rng(789);
    // Nothing to repair, a minimum in every block, then only in the
    // last token of an eight-token group at the end of the down input.
    for (int mode : {0, 1, 2}) {
        for (int t = 0; t < max_nt; ++t) {
            for (int i = 0; i < bytes; i += 34) {
                uint16_t scale = 0x1800 + (rng() & 1023);
                if (i == 0) scale = t % 2 ? 0x8000 : 0;
                if (i == 34) scale = 1;
                std::memcpy(input[t] + i, &scale, 2);
                for (int j = 2; j < 34; ++j) input[t][i + j] = uint8_t(int(rng() % 255) - 127);
                if (mode == 1) input[t][i + 2 + t] = 128;
            }
            if (mode == 2 && t == 7) input[t][F / 32 * 34 - 1] = 128;
            a[t] = input[t];
            u[t] = std::memcpy(unaligned[t] + 1, input[t], bytes);
            l[t] = left.data() + t * N;
            r[t] = right.data() + t * N;
        }
        for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, max_nt}) {
            for (float limit : {0.f, 10.f}) {
                cpu::SwiGlu glu{limit};
                for (bool down : {false, true}) {
                    if (down && limit) continue;
                    int end = down ? N : F;
                    for (int first : {0, 7, 13, 16, end - 17}) {
                        std::fill(left.begin(), left.end(), -1234.f);
                        std::fill(right.begin(), right.end(), -1234.f);
                        int last = first == 0 ? 1 : std::min(first + 35, end);
                        if (down) {
                            cpu::mxfp4_512_down_rows(x.data() + 34 * matrix, F / 32 * 17, F,
                                                     a, nt, l, first, last);
                            host_down(blob, u, nt, r, first, last);
                        } else {
                            cpu::mxfp4_512_gu_rows(x.data(), N / 32 * 17, matrix * 17, N,
                                                   glu, a, nt, l, first, last);
                            host_gu(blob, glu, u, nt, r, first, last);
                        }
                        if (std::memcmp(left.data(), right.data(), left.size() * sizeof(float))) {
                            std::fprintf(stderr, "%s nt=%d mode=%d limit=%g rows=[%d,%d)\n",
                                         down ? "down" : "gate/up", nt, mode, limit, first, last);
                            throw std::runtime_error("unaligned compact dot differs from native");
                        }
                    }
                }
            }
        }
    }
}
#endif

int main(int argc, char** argv) {
    std::vector<uint8_t> x(host::native_bytes);
    std::mt19937 rng(173);
    for (auto& v : x) v = uint8_t(rng());
    for (int i = 0; i < host::total; ++i) x[17 * i] = 120 + (rng() & 1);
    verify(x);
    for (int i = 0; i < host::total; ++i) {
        x[17 * i] = 120 + (rng() & 1);
        for (int j = 1; j <= 16; ++j) x[17 * i + j] &= 0xee;
    }
    verify(x);
    for (int i = 0; i < host::total; ++i) x[17 * i] = 116 + (rng() & 15);
    verify(x);
    // Enumerate all 256 ordered pairs, including every exception exponent.
    for (auto& v : x) v = uint8_t(rng());
    for (int i = 0; i < host::total; i += 2) {
        x[17 * i] = 116 + ((i / 2) & 15);
        x[17 * (i + 1)] = 116 + ((i / 32) & 15);
    }
    verify(x);
#ifdef FASTMX_TEST_DOT
    verify_dots(x);
#endif
    // Exercise every possible patch field, including the last row in each group.
    for (int g = 0; g < host::groups; ++g) {
        x[17 * host::group_start(g)] = 116;
        x[17 * (host::group_start(g + 1) - 1)] = 131;
    }
    auto bad = host_pack(x.data());
    bad[host::patches + 1] = 255;
    check(!host_valid(bad.data(), bad.size()));
    x[0] = 115;
    try {
        host_pack(x.data());
        check(false);
    } catch (const std::invalid_argument&) {}
    try {
        host_pack(x.data(), x.size() - 1);
        check(false);
    } catch (const std::invalid_argument&) {}
    if (argc == 2) {
        std::ifstream in(argv[1], std::ios::binary);
        for (int i = 0; i < 12; ++i) {
            in.ignore(3 * 4 + host::N * 4);
            check(bool(in.read(reinterpret_cast<char*>(x.data()), x.size())));
            verify(x);
        }
        check(in.peek() == EOF);
    }
    std::puts("CPU archive round trips and validation passed");
}
