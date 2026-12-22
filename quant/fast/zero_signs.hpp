#pragma once
// Optional offline round trip for normalized FMX1. A bit per numerical
// zero, in native byte order, low nibble first. No serving allocation.
#include "../../basalt/src/fmx/gpu.hpp"

namespace zero_signs {
using fastmx::require;
constexpr char magic[] = "FMX1ZS1\n";

inline std::vector<uint8_t> encode(const uint8_t* src, uint8_t* normalized) {
    std::vector<uint8_t> signs;
    signs.reserve(600000);
    unsigned value = 0, bit = 0;
    for (unsigned i = 0; i < fastmx::blocks; ++i) {
        *normalized++ = *src++;
        for (int j = 0; j < 16; ++j) {
            unsigned x = *src++;
            *normalized++ = fastmx::canonical(x);
            for (int shift : {0, 4}) {
                if ((x >> shift) & 7) continue;
                value |= ((x >> (shift + 3)) & 1) << bit;
                if (++bit == 8) {
                    signs.push_back(uint8_t(value));
                    bit = value = 0;
                }
            }
        }
    }
    if (bit) signs.push_back(uint8_t(value));
    return signs;
}

inline void restore(uint8_t* normalized, const std::vector<uint8_t>& signs) {
    size_t n = 0;
    for (unsigned i = 0; i < fastmx::blocks; ++i) {
        ++normalized;
        for (int j = 0; j < 16; ++j, ++normalized) {
            for (int shift : {0, 4}) {
                if ((*normalized >> shift) & 15) continue;
                require(n / 8 < signs.size());
                *normalized |= ((signs[n / 8] >> (n & 7)) & 1) << (shift + 3);
                ++n;
            }
        }
    }
    require((n + 7) / 8 == signs.size());
    if (n & 7) require((signs.back() >> (n & 7)) == 0);
}
} // namespace zero_signs
