#pragma once
#include "ans.hpp"
#include <immintrin.h>

namespace mx {
// 32 parallel rANS states per 16 rows. The low and high nibbles form
// independent lanes. Compact refill words follow their consumption order.
struct VectorStream {
    struct States {
        uint32_t x[32];
        uint32_t offset;
    };
    std::vector<uint16_t> buf;
    std::vector<States> group;
    std::vector<uint8_t> flags;
    explicit VectorStream(int length) : buf(weights), group(blocks / length), flags(blocks / 8) {}

    size_t encode(const uint8_t* src, const Model& model, int length) {
        auto* p = buf.data() + weights;
        for (int first = 0; first < blocks; first += length) {
            auto& g = group[first / length];
            std::fill_n(g.x, 32, 65536u);
            for (int i = first + length - 1; i >= first; --i) {
                const auto* b = src + 17 * i;
                bool simple = model.context && Model::simple(b);
                if (simple) flags[i / 8] |= 1u << (i % 8);
                const auto& t = model.table(*b, simple);
                for (int j = 15; j >= 0; --j) t.put(g.x[j + 16], p, b[j + 1] >> 4);
                for (int j = 15; j >= 0; --j) t.put(g.x[j], p, b[j + 1] & 15);
            }
            g.offset = p - buf.data();
        }
        // Remove unused scratch and make the offsets relative to the stored stream.
        uint32_t skip = p - buf.data();
        for (auto& g : group) g.offset -= skip;
        std::vector<uint16_t>(p, buf.data() + weights).swap(buf);
        return 2 * buf.size() + group.size() * sizeof(States) + flags.size();
    }
    static inline __m128i get(__m512i& x, const Table& t, const uint16_t*& p) {
        const auto mask = _mm512_set1_epi32(4095);
        auto info = _mm512_i32gather_epi32(_mm512_and_si512(x, mask), t.decode, 4);
        auto f = _mm512_and_si512(_mm512_srli_epi32(info, 12), mask);
        x = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_srli_epi32(x, 12), f), _mm512_and_si512(info, mask));
        __mmask16 m = _mm512_cmplt_epu32_mask(x, _mm512_set1_epi32(65536));
        auto add = _mm256_maskz_expandloadu_epi16(m, p);
        p += __builtin_popcount(m);
        x = _mm512_or_si512(_mm512_mask_slli_epi32(x, m, x, 16), _mm512_cvtepu16_epi32(add));
        return _mm512_cvtepi32_epi8(_mm512_srli_epi32(info, 24));
    }
    void decode(uint8_t* dst, const Scales& scales, const Model& model, int length, size_t j) const {
        uint8_t exps[Scales::rows * N / 32];
        scales.restore(j, exps);
        const auto& g = group[j];
        const uint16_t* p = buf.data() + g.offset;
        auto lo = _mm512_loadu_si512(g.x), hi = _mm512_loadu_si512(g.x + 16);
        for (int k = 0; k < length; ++k, dst += 17) {
            dst[0] = exps[k];
            const auto& t = model.table(*dst, flags[(j * length + k) / 8] & (1u << (k % 8)));
            auto a = get(lo, t, p);
            auto b = get(hi, t, p);
            _mm_storeu_si128((__m128i*)(dst + 1), _mm_or_si128(a, _mm_slli_epi16(b, 4)));
        }
        auto end = _mm512_set1_epi32(65536);
        if (p != buf.data() + (j ? group[j - 1].offset : buf.size()) || _mm512_cmpneq_epi32_mask(lo, end) ||
            _mm512_cmpneq_epi32_mask(hi, end))
            std::abort();
    }
};
} // namespace mx
