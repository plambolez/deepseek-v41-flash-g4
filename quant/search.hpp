#pragma once
#include "books.hpp"
#include <immintrin.h>
#include <cstring>
#include <sys/syscall.h>
#include <asm/prctl.h>

namespace mx::search {
// 16-symbol histograms times a 16 x 128 matrix of squared distances.
// Divide 16-bit losses into two byte planes so AMX INT8 and VNNI can
// evaluate the same integer objective without rounding or saturation.
struct alignas(64) Loss {
    uint8_t bytes[8][2][4][64]{};
    void init(const Tables& tab) {
        for (int j = 0; j < 16; ++j)
            for (int b = 0; b < count; ++b) {
                unsigned v = tab.errors[j][b];
                for (int plane = 0; plane < 2; ++plane)
                    bytes[b / 16][plane][j / 4][4 * (b % 16) + j % 4] = v >> (8 * plane);
            }
        // Unused palette 127 must never win, even on an exact reconstruction.
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 4; ++j) bytes[7][1][k][60 + j] = 255;
    }
};

inline void enable_amx() {
    if (!__builtin_cpu_supports("amx-int8") || syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, 18) != 0)
        throw std::runtime_error("AMX INT8 is unavailable in this process");
}

inline void start_tiles() {
    struct alignas(64) Config {
        uint8_t palette = 1, start = 0, reserved[14]{};
        uint16_t cols[16]{};
        uint8_t rows[16]{};
    } cfg;
    static_assert(sizeof(cfg) == 64);
    // tmm0 = frequencies, tmm1 = four interleaved rows of losses.
    cfg.cols[0] = 16;
    cfg.rows[0] = 16;
    cfg.cols[1] = 64;
    cfg.rows[1] = 4;
    for (int j = 2; j < 4; ++j) {
        cfg.cols[j] = 64;
        cfg.rows[j] = 16;
    }
    _tile_loadconfig(&cfg);
}

enum Kernel { reference, vnni, amx };
struct alignas(64) Batch {
    uint8_t h[16][16]{};
    int index[16];
    int used = 0;

    inline void add(const uint8_t* src, int i) {
        auto& row = h[used];
        std::memset(row, 0, 16);
        for (int k = 1; k <= 16; ++k) {
            ++row[src[k] & 15];
            ++row[src[k] >> 4];
        }
        index[used++] = i;
    }
    inline static __m512i key(__m512i lo, __m512i hi, int group) {
        // Preserve first-palette tie breaking by comparing (loss,index).
        auto v = _mm512_add_epi32(lo, _mm512_slli_epi32(hi, 8));
        auto b = _mm512_add_epi32(_mm512_set1_epi32(16 * group),
                                  _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        return _mm512_or_si512(_mm512_slli_epi32(v, 7), b);
    }
    inline void vector_search(const Loss& t, int s, uint8_t* tags) const {
        for (int r = 0; r < used; ++r) {
            __m512i best = _mm512_set1_epi32(-1);
            for (int g = 0; g < 8; ++g) {
                auto lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
                for (int k = 0; k < 4; ++k) {
                    int word;
                    std::memcpy(&word, &h[r][4 * k], 4);
                    auto a = _mm512_set1_epi32(word);
                    lo = _mm512_dpbusd_epi32(lo, _mm512_load_si512(t.bytes[g][0][k]), a);
                    hi = _mm512_dpbusd_epi32(hi, _mm512_load_si512(t.bytes[g][1][k]), a);
                }
                best = _mm512_min_epu32(best, key(lo, hi, g));
            }
            tags[index[r]] = 128 * s + (_mm512_reduce_min_epu32(best) & 127);
        }
    }
    inline void tile_search(const Loss& t, int s, uint8_t* tags) const {
        alignas(64) __m512i lo[16], hi[16], best[16];
        _tile_loadd(0, h, 16);
        for (int g = 0; g < 8; ++g) {
            _tile_zero(2);
            _tile_zero(3);
            _tile_loadd(1, t.bytes[g][0], 64);
            _tile_dpbuud(2, 0, 1);
            _tile_loadd(1, t.bytes[g][1], 64);
            _tile_dpbuud(3, 0, 1);
            _tile_stored(2, lo, 64);
            _tile_stored(3, hi, 64);
            for (int r = 0; r < 16; ++r) {
                auto v = key(lo[r], hi[r], g);
                best[r] = g == 0 ? v : _mm512_min_epu32(best[r], v);
            }
        }
        for (int r = 0; r < used; ++r) tags[index[r]] = 128 * s + (_mm512_reduce_min_epu32(best[r]) & 127);
    }
};

struct Search {
    const Dictionary& d;
    Loss loss[2];
    explicit Search(const Dictionary& dict) : d(dict) {
        for (int s = 0; s < 2; ++s) loss[s].init(d.tab[s]);
    }
    template <Kernel mode> void select(const uint8_t* p, uint8_t* tags, int length) const {
        Batch batches[2];
        auto flush = [&](int s) {
            Batch& b = batches[s];
            if (mode == amx)
                b.tile_search(loss[s], s, tags);
            else
                b.vector_search(loss[s], s, tags);
            b.used = 0;
        };
        for (int i = 0; i < length; ++i, p += 17) {
            unsigned s = p[0] - 120;
            if (s > 1)
                tags[i] = 127;
            else if constexpr (mode == reference)
                tags[i] = s * 128 + d.tab[s].choose(histogram(p)).index;
            else {
                batches[s].add(p, i);
                if (batches[s].used == 16) flush(s);
            }
        }
        for (int s = 0; s < 2; ++s)
            if (batches[s].used) flush(s);
    }
};
} // namespace mx::search
