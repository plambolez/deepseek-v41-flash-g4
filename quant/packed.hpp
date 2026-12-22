#pragma once
#include "books.hpp"
#include "scales.hpp"
#include <cstring>

namespace mx {
// 12 code bytes per block, then an independent selector plane, then the
// exception stream. 127 preserves the low three code bits, four sign bytes
// and the original exponent. Group offsets are in records, not bytes.
struct Packed {
    static constexpr int rows = Scales::rows;
    int width;
    std::vector<uint8_t> payload, tags, literals;
    std::vector<uint32_t> starts;
    // Scratch reference for correctness checks is deliberately kept separate.
    Packed(const uint8_t* src, int n, const Dictionary& d, std::vector<int8_t>& reference,
           unsigned keep_from = UINT32_MAX, const uint8_t* chosen = nullptr)
        : width(n / 32), payload(12 * blocks), tags(blocks) {
        reference.resize(weights);
        for (int i = 0; i < blocks; ++i, src += 17) {
            if (i % (rows * width) == 0) starts.push_back(literals.size() / 5);
            int scale = src[0];
            const Tables* tab = nullptr;
            int b = 0;
            if (chosen) {
                if (chosen[i] != 127) {
                    if (scale != 120 + (chosen[i] >> 7) || chosen[i] == 255) std::abort();
                    tab = &d.tab[scale - 120];
                    b = chosen[i] & 127;
                }
            } else if (scale == 120 || scale == 121) {
                auto& t = d.tab[scale - 120];
                auto choice = t.choose(histogram(src));
                if ((choice.loss << (2 * (scale - 120))) < keep_from) {
                    tab = &t;
                    b = choice.index;
                }
            }
            tags[i] = tab ? b + 128 * (scale - 120) : 127;
            if (!tab) literals.push_back(scale);
            for (int k = 0; k < 4; ++k) {
                uint32_t packed = 0;
                uint8_t signs = 0;
                for (int j = 0; j < 8; ++j) {
                    int col = 8 * k + j;
                    int x = (src[1 + col % 16] >> (col >= 16 ? 4 : 0)) & 15;
                    int code = tab ? tab->codes[x][b] : x & 7;
                    packed |= code << (3 * j);
                    signs |= (x >> 3) << j;
                    reference[32 * i + col] = tab ? tab->books[b][code] : values[x] * units;
                }
                if (!tab) literals.push_back(signs);
                for (int j = 0; j < 3; ++j) payload[12 * i + 3 * k + j] = packed >> (8 * j);
            }
        }
        starts.push_back(literals.size() / 5);
    }
    size_t bytes() const { return payload.size() + tags.size() + literals.size() + 4 * starts.size(); }

    // Decode two blocks scalar-wise to handle exceptions in either half.
    void decode_pair(int i, uint32_t& next, const Dictionary& d, int8_t* dst, uint8_t* exps) const {
        for (int k = 0; k < 2; ++k) {
            int id = tags[i + k];
            bool raw = id == 127;
            const auto* side = raw ? literals.data() + 5 * next++ : nullptr;
            exps[k] = raw ? side[0] : 120 + (id >> 7);
            const auto* src = payload.data() + 12 * (i + k);
            for (int j = 0; j < 32; ++j) {
                int bit = 3 * j;
                int q = src[bit / 8] >> (bit % 8);
                if (bit % 8 > 5) q |= src[bit / 8 + 1] << (8 - bit % 8);
                q &= 7;
                if (raw) {
                    q += 8 * ((side[1 + j / 8] >> (j % 8)) & 1);
                    dst[32 * k + j] = values[q] * units;
                } else
                    dst[32 * k + j] = d.tab[id >> 7].books[id & 127][q];
            }
        }
    }
};
} // namespace mx
