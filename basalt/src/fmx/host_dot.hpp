#pragma once
#include "host.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include <immintrin.h>

namespace fastmx {
namespace host {
// For each pair of 4-bit exponents minus 116, produce the exact scales of
// Basalt's native MXFP4 dot. Only four cache lines in the common case.
struct alignas(64) PairScale {
    uint32_t v[256][16]{};
    constexpr PairScale() {
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 16; ++j)
                v[i][j] = (uint32_t(115 + ((i >> (j >= 8 ? 4 : 0)) & 15))) << 23;
    }
};
inline constexpr PairScale pair_scale{};

// One cache line per Q8 pair and one shared line for all of its scales.
// Six gate/up inputs need 35 KiB of scratch instead of 90 KiB.
template <int NT>
struct alignas(64) TokenPair {
    __m512i a[NT];
    float d[NT][2];
};

inline float reduce(__m512 t) {
    auto x = _mm256_add_ps(_mm512_castps512_ps256(t), _mm512_extractf32x8_ps(t, 1));
    auto s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

template <int NT, int NP>
inline bool prepare(TokenPair<NT> (&tb)[NP], const void* const* act) {
    __mmask64 has_min = 0;
    for (int i = 0; i < NP; ++i) {
        for (int t = 0; t < NT; ++t) {
            const auto* x = static_cast<const uint8_t*>(act[t]) + i * 68;
            auto& dst = tb[i];
            auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 2));
            auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 36));
            auto a = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            dst.a[t] = _mm512_xor_si512(a, _mm512_set1_epi8(-128));
            has_min |= _mm512_cmpeq_epi8_mask(dst.a[t], _mm512_setzero_si512());
            dst.d[t][0] = _cvtsh_ss(get16(x));
            dst.d[t][1] = _cvtsh_ss(get16(x + 34));
        }
    }
    return has_min != 0;
}

template <int NT, bool repair>
inline void update(__m512 (&acc)[NT], const TokenPair<NT>& tb, __m512i w, uint8_t scales_idx) {
    auto ws = _mm512_castsi512_ps(_mm512_load_si512(pair_scale.v[scales_idx]));
    const auto zero = _mm512_setzero_si512();
    const auto bias = _mm512_set1_epi8(-128);
    // VNNI takes unsigned by signed bytes. Share -128 * sum(w) across
    // tokens, then add sum((x + 128) * w) in the same four-byte lanes.
    const auto correction = _mm512_dpbusd_epi32(zero, bias, _mm512_sub_epi8(zero, w));
    for (int t = 0; t < NT; ++t) {
        auto d = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(tb.d[t][0]), _mm512_set1_ps(tb.d[t][1]));
        __m512i p;
        if constexpr (repair) {
            // Imported -128 needs native wrapping byte negation.
            auto x = _mm512_xor_si512(tb.a[t], bias);
            auto signed_x = _mm512_mask_sub_epi8(x, _mm512_movepi8_mask(w), zero, x);
            p = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(w), signed_x);
        } else {
            p = _mm512_dpbusd_epi32(correction, tb.a[t], w);
        }
        acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws), _mm512_cvtepi32_ps(p), acc[t]);
    }
}

// Decode four blocks per cache line. Two adjacent FMA operations per
// accumulator preserve the reference order, including for verification rows.
template <int NT, bool repair>
inline void line(__m512 (&acc)[NT], const TokenPair<NT>& lo, const TokenPair<NT>& hi, const uint8_t* src,
                 const uint8_t* exps) {
    const auto lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const auto mask = _mm512_set1_epi8(15);
    auto raw = _mm512_loadu_si512(src);
    auto w0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, mask));
    auto w1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask));
    update<NT, repair>(acc, lo, w0, exps[0]);
    update<NT, repair>(acc, hi, w1, exps[1]);
}

template <int PF>
inline void prefetch(const uint8_t* src) {
    if constexpr (PF > 0)
        _mm_prefetch(reinterpret_cast<const char*>(reinterpret_cast<uintptr_t>(src) + PF * 64), _MM_HINT_T0);
    if constexpr (PF < 0)
        _mm_prefetch(reinterpret_cast<const char*>(reinterpret_cast<uintptr_t>(src) - PF * 64), _MM_HINT_NTA);
}

inline void dense_tile(const uint8_t* b, int g, uint8_t* weights, uint8_t* exp) {
    scales<dense_flags>(b, g, exp);
    decode_tile(b, g, [&](int j, const uint8_t* data) { std::memcpy(weights + j * 16, data, 16); });
    int n = group_start(g + 1) - group_start(g);
    // Transpose four blocks in place into the same order used by CPU1.
    for (int i = 0; i < n; i += 4) {
        auto* p = weights + 16 * i;
        auto v = _mm512_load_si512(p);
        auto a = _mm512_shuffle_i64x2(v, v, _MM_SHUFFLE(1, 1, 0, 0));
        auto c = _mm512_shuffle_i64x2(v, v, _MM_SHUFFLE(3, 3, 2, 2));
        auto l = _mm512_mask_srli_epi16(a, 0xff00ff00u, a, 4);
        auto h = _mm512_mask_slli_epi16(c, 0x00ff00ffu, c, 4);
        auto mask = _mm512_set1_epi8(15);
        _mm512_store_si512(p, _mm512_or_si512(_mm512_and_si512(l, mask), _mm512_andnot_si512(mask, h)));
    }
}

template <bool GU, int NT, bool repair, int PF, int step, bool dense, int NP>
void compute(const uint8_t* b, const basalt::kernels::cpu::SwiGlu& glu, const TokenPair<NT> (&tb)[NP],
             float* const* out, int r0, int r1) {
    constexpr int start = GU ? 0 : 2 * gu_groups;
    constexpr int stride = NP * 32;
    const auto* w = b + codes + (GU ? 0 : 2 * matrix * 16);
    for (int r = r0; r < r1;) {
        int g = r / rows, end = std::min(r1, (g + 1) * rows);
        alignas(64) uint8_t s0[rows * NP], s1[rows * NP];
        alignas(64) uint8_t restored[dense ? rows * stride * (GU ? 2 : 1) : 1];
        if constexpr (dense) {
            dense_tile(b, start + g, restored, s0);
            if constexpr (GU) dense_tile(b, gu_groups + g, restored + rows * stride, s1);
        } else {
            scales(b, start + g, s0);
            if constexpr (GU) scales(b, gu_groups + g, s1);
        }
        if constexpr (step == 4 && !dense) {
            for (; r + (GU ? 2 : 4) <= end; r += GU ? 2 : 4) {
                const auto* w0 = w + r * stride;
                const auto* e0 = s0 + (r % rows) * NP;
                const auto* w1 = GU ? w0 + matrix * 16 : w0 + 2 * stride;
                const auto* e1 = GU ? s1 + (r % rows) * NP : e0 + 2 * NP;
                __m512 a[NT]{}, d[NT]{}, a2[NT]{}, d2[NT]{};
                for (int i = 0; i < NP; i += 2) {
                    prefetch<PF>(w0 + i * 32);
                    prefetch<PF>(w1 + i * 32);
                    prefetch<PF>(w0 + i * 32 + stride);
                    prefetch<PF>(w1 + i * 32 + stride);
                    line<NT, repair>(a, tb[i], tb[i + 1], w0 + i * 32, e0 + i);
                    line<NT, repair>(d, tb[i], tb[i + 1], w1 + i * 32, e1 + i);
                    line<NT, repair>(a2, tb[i], tb[i + 1], w0 + i * 32 + stride, e0 + i + NP);
                    line<NT, repair>(d2, tb[i], tb[i + 1], w1 + i * 32 + stride, e1 + i + NP);
                }
                for (int t = 0; t < NT; ++t) {
                    if constexpr (GU) {
                        out[t][r] = basalt::kernels::cpu::swiglu(glu, reduce(a[t]), reduce(d[t]));
                        out[t][r+1] = basalt::kernels::cpu::swiglu(glu, reduce(a2[t]), reduce(d2[t]));
                    } else {
                        out[t][r] = reduce(a[t]);
                        out[t][r+1] = reduce(a2[t]);
                        out[t][r+2] = reduce(d[t]);
                        out[t][r+3] = reduce(d2[t]);
                    }
                }
            }
        }
        for (; r < end; r += GU ? 1 : 2) {
            const auto* w0 = dense ? restored + (r % rows) * stride : w + r * stride;
            const auto* e0 = s0 + (r % rows) * NP;
            bool second = GU || r + 1 < end;
            const auto* w1 = GU ? w0 + (dense ? rows * stride : matrix * 16) : w0 + stride;
            const auto* e1 = GU ? s1 + (r % rows) * NP : e0 + NP;
            __m512 a[NT]{}, d[NT]{};
            // Avoid pulling the next worker's rows into this core on short tasks.
            const int remaining = (r1 - r - (GU ? 1 : 2)) * (stride / 64);
            const bool ahead = PF != 0 && remaining >= (PF < 0 ? -PF : PF);
            for (int i = 0; i < NP; i += 2) {
                if (ahead) {
                    prefetch<PF>(w0 + i * 32);
                    if (second) prefetch<PF>(w1 + i * 32);
                }
                line<NT, repair>(a, tb[i], tb[i + 1], w0 + i * 32, e0 + i);
                if (second) line<NT, repair>(d, tb[i], tb[i + 1], w1 + i * 32, e1 + i);
            }
            for (int t = 0; t < NT; ++t) {
                if constexpr (GU) {
                    out[t][r] = basalt::kernels::cpu::swiglu(glu, reduce(a[t]), reduce(d[t]));
                } else {
                    out[t][r] = reduce(a[t]);
                    if (second) out[t][r + 1] = reduce(d[t]);
                }
            }
        }
        r = end;
    }
}

template <bool GU, int NT, int PF=-32, int step=2>
void batch(const uint8_t* b, const basalt::kernels::cpu::SwiGlu& glu, const void* const* act,
           float* const* out, int r0, int r1) {
    TokenPair<NT> tb[(GU ? N : F) / 64];
    bool repair = prepare(tb, act);
    if (get32(b) == dense_magic) {
        if (repair) compute<GU, NT, true, 0, 2, true>(b, glu, tb, out, r0, r1);
        else compute<GU, NT, false, 0, 2, true>(b, glu, tb, out, r0, r1);
    } else {
        if (repair) compute<GU, NT, true, 0, 2, false>(b, glu, tb, out, r0, r1);
        else compute<GU, NT, false, PF, step, false>(b, glu, tb, out, r0, r1);
    }
}

template <bool GU>
inline void run(const uint8_t* b, const basalt::kernels::cpu::SwiGlu& glu, const void* const* act,
                int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    if (r0 < 0 || r1 > (GU ? F : N)) throw std::invalid_argument("invalid MXFP4 row interval");
    for (int t = 0; t < nt; t += 8) {
        switch (nt - t) {
            case 1: batch<GU, 1>(b, glu, act + t, out + t, r0, r1); break;
            case 2: batch<GU, 2>(b, glu, act + t, out + t, r0, r1); break;
            case 3: batch<GU, 3>(b, glu, act + t, out + t, r0, r1); break;
            case 4: batch<GU, 4>(b, glu, act + t, out + t, r0, r1); break;
            case 5: batch<GU, 5>(b, glu, act + t, out + t, r0, r1); break;
            case 6: batch<GU, 6>(b, glu, act + t, out + t, r0, r1); break;
            case 7: batch<GU, 7>(b, glu, act + t, out + t, r0, r1); break;
            default: batch<GU, 8>(b, glu, act + t, out + t, r0, r1); break;
        }
    }
}
} // namespace host

inline void host_gu(const uint8_t* blob, const basalt::kernels::cpu::SwiGlu& glu, const void* const* act,
                    int nt, float* const* ff, int r0, int r1) {
    host::run<true>(blob, glu, act, nt, ff, r0, r1);
}
inline void host_down(const uint8_t* blob, const void* const* act, int nt, float* const* out, int r0, int r1) {
    host::run<false>(blob, {}, act, nt, out, r0, r1);
}
} // namespace fastmx
