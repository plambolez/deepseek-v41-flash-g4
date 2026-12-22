#pragma once
// Four signed weights per lookup. Training on 16 experts/layer is disjoint
// from the evaluation experts. Never train on held-out vector frequencies.
#include "ans.hpp"
#include "c4n.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include <random>
#include <bit>
using namespace mx;

using Vec = std::array<int8_t, 4>;
constexpr int codes = 65536, books = 3;
using Counts = std::array<uint64_t, codes>;
using Profile = std::array<Counts, books>;

inline Vec unpack(int key) {
    Vec v;
    for (int j = 0; j < 4; ++j) v[j] = 8 * values[(key >> (4 * j)) & 15];
    return v;
}

inline int bucket(const uint8_t* src) {
    if (*src == 120) return Model::simple(src) ? 0 : 1;
    return *src == 121 ? 2 : -1;
}

struct Codebook {
    std::vector<Vec> entries;
    std::array<uint16_t, codes> index;
    std::array<uint32_t, codes> error;
    explicit Codebook(int size) : entries(size) {}

    void assign(const Counts& h, bool all) {
        std::vector<uint32_t> v(entries.size());
        std::vector<int> norm(entries.size());
        for (size_t i = 0; i < entries.size(); ++i)
            for (int j = 0; j < 4; ++j) {
                int c = entries[i][j];
                v[i] |= (unsigned(c + 96) << (8 * j));
                norm[i] += c * c;
            }
#pragma omp parallel for schedule(static, 64)
        for (int key = 0; key < codes; ++key)
            if (all || h[key]) {
                Vec x = unpack(key);
                int c = 0;
                for (int a : x) c += a * (a + 192);
                auto input = _mm512_set1_epi32(std::bit_cast<int>(x));
                __m512i best = _mm512_set1_epi32(-1);
                auto ids = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                for (int i = 0; i < int(entries.size()); i += 16) {
                    auto dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(&v[i]), input);
                    auto loss =
                        _mm512_sub_epi32(_mm512_add_epi32(_mm512_loadu_si512(&norm[i]), _mm512_set1_epi32(c)),
                                         _mm512_slli_epi32(dot, 1));
                    auto score = _mm512_or_si512(_mm512_slli_epi32(loss, 13), ids);
                    best = _mm512_min_epu32(score, best);
                    ids = _mm512_add_epi32(ids, _mm512_set1_epi32(16));
                }
                unsigned choice = _mm512_reduce_min_epu32(best);
                index[key] = choice & 8191;
                error[key] = choice >> 13;
            }
    }

    void train(const Counts& h, bool spread) {
        std::vector<int> order;
        for (int j = 0; j < codes; ++j)
            if (h[j]) order.push_back(j);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return h[a] > h[b]; });
        if (order.size() < entries.size()) std::abort();
        if (spread) {
            // Reserve half for the common vectors, seed the rest across
            // the entire observed alphabet to cover low-frequency tails.
            std::mt19937 rng(1214);
            std::shuffle(order.begin() + entries.size() / 2, order.end(), rng);
        }
        for (size_t k = 0; k < entries.size(); ++k) entries[k] = unpack(order[k]);
        for (int iter = 0; iter < 16; ++iter) {
            assign(h, false);
            std::vector<std::array<int64_t, 5>> sums(entries.size());
            for (int i : order) {
                Vec v = unpack(i);
                auto& row = sums[index[i]];
                for (int j = 0; j < 4; ++j) row[j] += int64_t(h[i]) * v[j];
                row[4] += h[i];
            }
            for (size_t k = 0; k < entries.size(); ++k)
                if (sums[k][4])
                    for (int j = 0; j < 4; ++j) entries[k][j] = std::round(double(sums[k][j]) / sums[k][4]);
        }
        assign(h, true);
        // Exhaustively check each chosen index's cost with scalar arithmetic.
        for (int i = 0; i < codes; ++i) {
            Vec v = unpack(i);
            unsigned cost = 0;
            for (int j = 0; j < 4; ++j) {
                int delta = v[j] - entries[index[i]][j];
                cost += delta * delta;
            }
            if (cost != error[i]) std::abort();
        }
    }
};
