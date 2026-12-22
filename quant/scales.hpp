#pragma once
#include "native.hpp"
#include <algorithm>
#include <vector>

namespace mx {
// Independently addressable groups. Each group covers at most 16 * 160 blocks.
// One bit distinguishes 120 and 121. Other exponents have a 12-bit position
// and 4-bit literal relative to 116. Reject out-of-range data instead of clipping.
struct Scales {
    static constexpr int rows = 16;
    int width;
    std::vector<uint8_t> bits;
    std::vector<uint32_t> starts;
    std::vector<uint16_t> patch;

    Scales(const uint8_t* src, int n) : width(n / 32), bits(blocks / 8) {
        if (n != N && n != F) throw std::runtime_error("bad columns");
        for (int i = 0; i < blocks; i += 8) {
            if (i % (rows * width) == 0) starts.push_back(patch.size());
            unsigned word = 0;
            for (int j = 0; j < 8; ++j) {
                unsigned e = src[(i + j) * 17];
                if (e < 116 || e > 131) throw std::runtime_error("out-of-range exponent");
                word |= (e & 1) << j;
                if (e != 120 && e != 121) patch.push_back((((i + j) % (rows * width)) << 4) | (e - 116));
            }
            bits[i / 8] = word;
        }
        starts.push_back(patch.size());
    }

    size_t bytes() const { return bits.size() + 4 * starts.size() + 2 * patch.size(); }

    void restore(int group, uint8_t* out) const {
        int count = width * rows;
        for (int k = 0; k < count; k += 8) {
            unsigned word = bits[(group * count + k) / 8];
            for (int j = 0; j < 8; ++j) out[k + j] = 120 + ((word >> j) & 1);
        }
        for (uint32_t t = starts[group]; t < starts[group + 1]; ++t) out[patch[t] >> 4] = 116 + (patch[t] & 15);
    }
};
} // namespace mx
