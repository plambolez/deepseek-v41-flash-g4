#pragma once
// Internal to host.hpp. CPU2 spends another flag on each block to identify
// restricted magnitudes. Within a 16-row tile keep three contiguous streams
// and decode set bits in order. All 32 sign bits are literal, including -0.
#if defined(__BMI2__) || defined(__AVX512VBMI__)
#include <immintrin.h>
#endif

namespace fastmx {
namespace host {
constexpr uint32_t dense_magic = 0x32555043;
constexpr int tags = codes, dense_flags = tags + total / 8, dense_starts = dense_flags + total / 8;
constexpr int streams = dense_starts + (groups + 1) * 4, dense_patches = streams + 12 * groups;
static_assert(gu_group % 64 == 0 && down_group % 64 == 0);

inline uint64_t get64(const uint8_t* src) {
    uint64_t x;
    std::memcpy(&x, src, 8);
    return x;
}
inline bool tagged(const uint8_t* b, int i) { return b[tags + i / 8] >> (i % 8) & 1; }

inline bool dense_valid(const uint8_t* b, uint32_t size) {
    auto cursor = offset(b, groups, dense_starts);
    for (int g = 0; g < groups; ++g) {
        int first = group_start(g), n = group_start(g + 1) - first, a = 0, c = 0;
        for (int j = first / 8; j < (first + n) / 8; j += 8) {
            uint64_t z = get64(b + tags + j), e = get64(b + dense_flags + j);
            a += std::popcount(z & ~e);
            c += std::popcount(z & e);
        }
        auto p = b + streams + 12 * g;
        if (get32(p) != cursor) return false;
        cursor += (29 * a + 1) / 2;
        if (get32(p + 4) != cursor) return false;
        cursor += (31 * c + 1) / 2;
        if (get32(p + 8) != cursor) return false;
        cursor += (n - a - c) * 16;
    }
    // One in-bounds lookahead byte for a final 116-bit packet.
    return aligned(cursor + 1) == size;
}

template <unsigned Base>
struct Quartets {
    // All reachable indices, including malformed packets, fit 4096 entries.
    uint16_t table[4096]{};
    constexpr Quartets() {
        for (unsigned j = 0; j < Base * Base * Base * Base; ++j) {
            unsigned digits = j;
            for (int i = 0; i < 4; ++i) {
                unsigned d = digits % Base;
                if constexpr (Base == 6) d = d < 2 ? d * 2 : d + 2;
                table[j] |= d << (i * 4);
                digits /= Base;
            }
        }
    }
};
template <unsigned Base>
inline uint32_t unpack8(uint32_t x) {
    constexpr unsigned radix = Base * Base * Base * Base;
    static constexpr Quartets<Base> lut{};
    return lut.table[x % radix] | (uint32_t(lut.table[x / radix]) << 16);
}
inline uint64_t signs(uint16_t s) {
#if defined(__BMI2__)
    return _pdep_u64(s, UINT64_C(0x8888888888888888));
#else
    uint64_t v = 0;
    for (int j = 0; j < 16; ++j) v |= uint64_t((s >> j) & 1) << (j * 4 + 3);
    return v;
#endif
}

template <unsigned Base>
inline void unpack_restricted(const uint8_t* src, unsigned index, uint8_t* out) {
    constexpr unsigned width = Base == 6 ? 21 : 23;
    constexpr uint32_t mask = (1u << width) - 1;
    unsigned start = index * (8 + width);
    __uint128_t v;
    std::memcpy(&v, src + start / 2, 16);
    v >>= (start & 1) * 4;
    uint64_t lo = signs(uint16_t(v)) | unpack8<Base>((v >> 32) & mask) |
                  uint64_t(unpack8<Base>((v >> (32 + width)) & mask)) << 32;
    uint64_t hi = signs(uint16_t(v >> 16)) | unpack8<Base>((v >> (32 + 2 * width)) & mask) |
                  uint64_t(unpack8<Base>((v >> (32 + 3 * width)) & mask)) << 32;
    std::memcpy(out, &lo, 8);
    std::memcpy(out + 8, &hi, 8);
}

#if defined(__AVX512VBMI__)
// Four 116- or 124-bit packets in one ZMM register. Gather the packed
// magnitudes and signs within that register instead of a per-digit table.
// The final byte selected by a magnitude field is at most 62.
template <unsigned Base>
struct alignas(64) Fields {
    uint8_t mag[64]{}, sign[64]{}, sign_bit[64]{};
    uint32_t shift[16]{};
    constexpr Fields() {
        constexpr unsigned width = Base == 6 ? 21 : 23;
        for (unsigned i = 0; i < 16; ++i) {
            unsigned start = (i / 4) * (32 + 4 * width) + 32 + (i % 4) * width;
            shift[i] = start & 7;
            for (unsigned j = 0; j < 4; ++j) mag[4 * i + j] = start / 8 + j;
        }
        for (unsigned i = 0; i < 8; ++i) {
            unsigned start = (i / 2) * (32 + 4 * width) + (i & 1) * 16;
            for (unsigned j = 0; j < 8; ++j) {
                sign[8 * i + j] = start / 8 + j;
                sign_bit[8 * i + j] = (start & 7) + j * 2;
            }
        }
    }
};

template <unsigned Base>
inline __m512i unpack_four(const uint8_t* src) {
    static constexpr Fields<Base> f{};
    constexpr unsigned width = Base == 6 ? 21 : 23;
    constexpr unsigned square = Base * Base, radix = square * square;
    constexpr unsigned k = ((1ull << 33) + radix - 1) / radix;
    // Error is below 1/divisor throughout each valid input range, so all
    // three rounded-up reciprocals produce exact integer quotients.
    static_assert((uint64_t(k) * radix - (1ull << 33)) * (radix * radix - 1) < (1ull << 33));
    constexpr unsigned k1 = (65535 + Base) / Base, k2 = (65535 + square) / square;
    static_assert((k1 * Base - 65536) * (radix - 1) < 65536);
    static_assert((k2 * square - 65536) * (radix - 1) < 65536);
    auto packet = _mm512_maskz_loadu_epi8((UINT64_C(1) << (16 + 2 * width)) - 1, src);
    auto m = _mm512_permutexvar_epi8(_mm512_load_si512(f.mag), packet);
    auto x = _mm512_and_si512(_mm512_srlv_epi32(m, _mm512_load_si512(f.shift)),
                              _mm512_set1_epi32((1 << width) - 1));
    // Split each 8-digit number into two 4-digit ones. A low-word
    // subtraction is sufficient because the remainder fits in 16 bits.
    auto even = _mm512_mul_epu32(x, _mm512_set1_epi32(k));
    auto odd = _mm512_mul_epu32(_mm512_srli_epi64(x, 32), _mm512_set1_epi32(k));
    auto high = _mm512_mask_blend_epi16(0x88888888u, _mm512_srli_epi64(even, 17), _mm512_slli_epi64(odd, 15));
    auto prod = _mm512_mullo_epi16(_mm512_srli_epi32(high, 16), _mm512_set1_epi16(radix));
    auto d = _mm512_mask_blend_epi16(0xaaaaaaaau, _mm512_sub_epi16(x, prod), high);
    // Convert four base-B digits to hexadecimal via
    // d + (16-B) * (floor(d/B) + 16 floor(d/B^2) + 256 floor(d/B^3)).
    auto q1 = _mm512_mulhi_epu16(d, _mm512_set1_epi16(k1));
    auto q2 = _mm512_mulhi_epu16(d, _mm512_set1_epi16(k2));
    auto q3 = _mm512_mulhi_epu16(q2, _mm512_set1_epi16(k1));
    auto sum = _mm512_add_epi16(q1, _mm512_add_epi16(_mm512_slli_epi16(q2, 4), _mm512_slli_epi16(q3, 8)));
    auto mag = _mm512_add_epi16(d, _mm512_mullo_epi16(sum, _mm512_set1_epi16(16 - Base)));
    if constexpr (Base == 6) {
        // Map 0..5 to {0,2,4,5,6,7} without carries between nibbles.
        auto bit = _mm512_set1_epi16(0x1111);
        auto ge2 = _mm512_and_si512(bit, _mm512_or_si512(_mm512_srli_epi16(mag, 1),
                                                        _mm512_srli_epi16(mag, 2)));
        auto eq1 = _mm512_andnot_si512(ge2, _mm512_and_si512(mag, bit));
        mag = _mm512_add_epi16(mag, _mm512_or_si512(eq1, _mm512_slli_epi16(ge2, 1)));
    }
    auto z = _mm512_permutexvar_epi8(_mm512_load_si512(f.sign), packet);
    auto bits = _mm512_multishift_epi64_epi8(_mm512_load_si512(f.sign_bit), z);
    auto spread = _mm512_mullo_epi16(_mm512_and_si512(bits, _mm512_set1_epi8(3)), _mm512_set1_epi16(72));
    return _mm512_or_si512(mag, _mm512_and_si512(spread, _mm512_set1_epi8(-120)));
}
#endif

template <unsigned Base, class Write>
inline void scatter(const uint8_t* src, unsigned& index, uint64_t mask, int j, Write write) {
    alignas(64) uint8_t tmp[64];
#if defined(__AVX512VBMI__)
    if ((index & 1) && mask) {
        unpack_restricted<Base>(src, index++, tmp);
        write(j + std::countr_zero(mask), tmp);
        mask &= mask - 1;
    }
    for (unsigned n = std::popcount(mask) / 4; n; --n, index += 4) {
        auto data = unpack_four<Base>(src + (index / 2) * (Base == 6 ? 29 : 31));
        _mm512_store_si512(tmp, data);
        for (int k = 0; k < 4; ++k) {
            write(j + std::countr_zero(mask), tmp + 16 * k);
            mask &= mask - 1;
        }
    }
#endif
    for (; mask; mask &= mask - 1) {
        unpack_restricted<Base>(src, index++, tmp);
        write(j + std::countr_zero(mask), tmp);
    }
}

template <class Write>
inline void decode_tile(const uint8_t* b, int g, Write write) {
    int first = group_start(g), n = group_start(g + 1) - first;
    auto p = b + streams + 12 * g;
    auto six = b + get32(p), seven = b + get32(p + 4), raw = b + get32(p + 8);
    unsigned a = 0, c = 0;
    for (int j = 0; j < n; j += 64) {
        int k = (first + j) / 8;
        uint64_t z = get64(b + tags + k), e = get64(b + dense_flags + k);
        scatter<6>(six, a, z & ~e, j, write);
        scatter<7>(seven, c, z & e, j, write);
        for (auto mask = ~z; mask; mask &= mask - 1) {
            write(j + std::countr_zero(mask), raw);
            raw += 16;
        }
    }
}

template <unsigned Base>
inline void append_restricted(uint8_t* dst, int index, const uint8_t* x) {
    constexpr unsigned width = Base == 6 ? 21 : 23;
    __uint128_t v = 0;
    for (int group = 0; group < 4; ++group) {
        unsigned digits = 0;
        for (int j = group * 8 + 7; j >= group * 8; --j) {
            unsigned nibble = x[j / 2] >> ((j & 1) * 4);
            unsigned mag = nibble & 7;
            if constexpr (Base == 6) mag = mag < 4 ? mag / 2 : mag - 2;
            digits = digits * Base + mag;
            v |= __uint128_t(nibble >> 3 & 1) << j;
        }
        v |= __uint128_t(digits) << (32 + width * group);
    }
    unsigned start = index * (8 + width);
    dst += start / 2;
    if (start & 1) v = (v << 4) | (*dst & 15);
    std::memcpy(dst, &v, 16);
}

inline bool eligible(const uint8_t* x) {
    // Test all nibbles in parallel. For 120, reject magnitude 1 or 3.
    // For 121, reject 7. Other exponents always travel literally.
    uint64_t xa = get64(x + 1), xb = get64(x + 9), lo = UINT64_C(0x1111111111111111);
    if (*x == 120) return !(((xa & ~(xa >> 2)) | (xb & ~(xb >> 2))) & lo);
    if (*x == 121) return !(((xa & (xa >> 1) & (xa >> 2)) | (xb & (xb >> 1) & (xb >> 2))) & lo);
    return false;
}
} // namespace host

inline std::vector<uint8_t> host_pack_dense(const uint8_t* native, size_t nbytes = host::native_bytes) {
    using namespace host;
    if (!native || nbytes != native_bytes) throw std::invalid_argument("expected one 1214 MXFP4 expert");
    std::vector<uint8_t> b;
    b.reserve(dense_patches + 16 * total + 32768);
    b.resize(dense_patches);
    put32(b.data(), dense_magic);
    for (int g = 0; g < groups; ++g) {
        put32(b.data() + dense_starts + g * 4, uint32_t(b.size()));
        for (int i = group_start(g); i < group_start(g + 1); ++i) {
            unsigned e = native[17 * i];
            if (e < 116 || e > 131) throw std::invalid_argument("unexpected 1214 MXFP4 exponent");
            if (e != 120 && e != 121) {
                unsigned patch = ((i - group_start(g)) << 4) | (e - 116);
                b.push_back(uint8_t(patch));
                b.push_back(uint8_t(patch >> 8));
            }
            b[dense_flags + i / 8] |= (e & 1) << (i & 7);
            b[tags + i / 8] |= unsigned(eligible(native + i * 17)) << (i & 7);
        }
    }
    put32(b.data() + dense_starts + groups * 4, uint32_t(b.size()));
    for (int g = 0; g < groups; ++g) {
        int first = group_start(g), end = group_start(g + 1), a = 0, c = 0;
        for (int i = first; i < end; i += 64) {
            uint64_t z = get64(b.data() + tags + i / 8), e = get64(b.data() + dense_flags + i / 8);
            a += std::popcount(z & ~e);
            c += std::popcount(z & e);
        }
        uint32_t s6 = uint32_t(b.size()), s7 = s6 + (29 * a + 1) / 2, lit = s7 + (31 * c + 1) / 2;
        uint32_t length = lit + (end - first - a - c) * 16;
        auto p = b.data() + streams + 12 * g;
        put32(p, s6);
        put32(p + 4, s7);
        put32(p + 8, lit);
        b.resize(length + 1);
        a = c = 0;
        // A 116-bit store can overwrite one byte past its packed payload,
        // so write each stream in isolation, then rewrite the first literal.
        for (int pass = 0; pass < 3; ++pass) {
            for (int i = first; i < end; i += 64) {
                uint64_t z = get64(b.data() + tags + i / 8), e = get64(b.data() + dense_flags + i / 8);
                uint64_t mask = pass == 0 ? z & ~e : pass == 1 ? z & e : ~z;
                for (; mask; mask &= mask - 1) {
                    auto x = native + (i + std::countr_zero(mask)) * 17 + 1;
                    if (pass == 0) append_restricted<6>(b.data() + s6, a++, x);
                    else if (pass == 1) append_restricted<7>(b.data() + s7, c++, x);
                    else {
                        std::memcpy(b.data() + lit, x, 16);
                        lit += 16;
                    }
                }
            }
        }
        b.resize(length);
    }
    b.resize(aligned(uint32_t(b.size()) + 1));
    put32(b.data() + 4, uint32_t(b.size()));
    return b;
}
} // namespace fastmx
