#pragma once
#include "native.hpp"
#include <algorithm>
#include <fstream>
#include <limits>
#include <vector>

namespace mx {
// 120 and 121 each get 127 eight-level palettes. Each entry is E2M1 * 16
// (the doubled integer table * 8). One-byte selector 127 is an exact escape.
constexpr int count = 127, units = 8;
using Book = std::array<int8_t, 8>;
using Hist = std::array<uint32_t, 16>;

inline Hist histogram(const uint8_t* p) {
    Hist h{};
    for (int j = 1; j <= 16; ++j) {
        ++h[p[j] & 15];
        ++h[p[j] >> 4];
    }
    return h;
}

struct Tables {
    std::array<Book, count> books{};
    uint8_t codes[16][count]{};
    // Keep contiguous costs for vectorized evaluation of every palette.
    alignas(64) uint32_t errors[16][128]{};

    void update() {
        for (int j = 0; j < 16; ++j) {
            for (int b = 0; b < count; ++b) {
                unsigned best = UINT32_MAX;
                for (int k = 0; k < 8; ++k) {
                    int d = books[b][k] - units * values[j];
                    if (unsigned(d * d) < best) {
                        best = d * d;
                        codes[j][b] = k;
                    }
                }
                errors[j][b] = best;
            }
        }
    }

    struct Choice {
        int index;
        unsigned loss, fixed;
    };
    Choice choose(const Hist& h) const {
        alignas(64) uint32_t cost[128]{};
        for (int j = 0; j < 16; ++j)
            if (h[j]) {
                for (int b = 0; b < 128; ++b) cost[b] += h[j] * errors[j][b];
            }
        unsigned loss = *std::min_element(cost, cost + count);
        return {int(std::find(cost, cost + count, loss) - cost), loss, cost[0]};
    }
};

struct Dictionary {
    Tables tab[2];
    void save(const std::string& path) const {
        std::ofstream out(path);
        for (const Tables& t : tab)
            for (const Book& book : t.books) {
                for (int v : book) out << v << ' ';
                out << '\n';
            }
        if (!out) throw std::runtime_error("cannot save dictionary");
    }
    explicit Dictionary(const std::string& path) {
        std::ifstream in(path);
        for (Tables& t : tab) {
            for (Book& book : t.books)
                for (auto& v : book) {
                    int n;
                    if (!(in >> n) || std::abs(n) > 96) throw std::runtime_error("invalid dictionary");
                    v = n;
                }
            t.update();
        }
    }
    Dictionary() = default;
};
} // namespace mx
