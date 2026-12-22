// Fit a palette set to a deterministic sample, using expert IDs 0..15 only.
#include "books.hpp"
#include <numeric>
#include <random>

using namespace mx;

void add(Hist& sum, const Hist& h) {
    for (int j = 0; j < 16; ++j) sum[j] += h[j];
}

// Exact one-dimensional least-squares clustering for the 15 unique values.
// The optimal clusters are consecutive in sorted order. Round centroids to
// the int8 grid during fitting, including the cost of rounding in the DP.
Book fit(const Hist& h) {
    int64_t w[16]{}, x[16]{}, xx[16]{};
    constexpr int order[] = {15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7};
    for (int i = 1; i <= 15; ++i) {
        int j = order[i - 1];
        int64_t v = units * values[j], n = h[j] + (j == 0 ? h[8] : 0);
        w[i] = w[i - 1] + n;
        x[i] = x[i - 1] + n * v;
        xx[i] = xx[i - 1] + n * v * v;
    }
    struct Cell {
        int64_t cost = INT64_MAX;
        int prev = -1, v = 0;
    };
    Cell dp[9][16];
    dp[0][0].cost = 0;
    for (int k = 1; k <= 8; ++k)
        for (int i = k; i <= 15; ++i) {
            auto& dst = dp[k][i];
            for (int a = k - 1; a < i; ++a) {
                if (dp[k - 1][a].cost == INT64_MAX) continue;
                int64_t n = w[i] - w[a], sum = x[i] - x[a];
                int v = n ? int(std::round(double(sum) / n)) : units * values[order[a]];
                int64_t cost = dp[k - 1][a].cost + xx[i] - xx[a] - 2 * v * sum + v * v * n;
                if (cost < dst.cost) dst = {cost, a, v};
            }
        }
    Book book{};
    for (int k = 8, i = 15; k; --k) {
        book[k - 1] = dp[k][i].v;
        i = dp[k][i].prev;
    }
    return book;
}

int main(int argc, char** argv) {
    if (argc != 3) throw std::runtime_error("train DIRECTORY BOOKS");
    std::vector<Hist> data[2];
    std::mt19937 rng(1214);
    for (int l = 0; l < layers; ++l) {
        Layer layer(argv[1], l);
        for (int e = 0; e < 16; ++e)
            for (int m = 0; m < 3; ++m)
                for (int i = 0; i < 256; ++i) {
                    auto p = layer.matrix(e, m) + 17 * (rng() % blocks);
                    if (*p == 120 || *p == 121) data[*p - 120].push_back(histogram(p));
                }
    }
    Dictionary dict;
    for (int s = 0; s < 2; ++s) {
        const auto& d = data[s];
        if (d.empty()) throw std::runtime_error("missing scale in sample");
        auto& t = dict.tab[s];
        Hist all{};
        for (const auto& h : d) add(all, h);
        t.books[0] = fit(all); // fixed 3-bit baseline kept as a choice throughout
        for (int b = 1; b < count; ++b) t.books[b] = fit(d[rng() % d.size()]);
        std::vector<int> choices(d.size());
        for (int step = 0; step < 20; ++step) {
            t.update();
#pragma omp parallel for
            for (size_t i = 0; i < d.size(); ++i) choices[i] = t.choose(d[i]).index;
            Hist sums[count]{};
            for (size_t i = 0; i < d.size(); ++i) add(sums[choices[i]], d[i]);
            for (int b = 1; b < count; ++b)
                t.books[b] =
                    fit(std::accumulate(sums[b].begin(), sums[b].end(), 0) ? sums[b] : d[rng() % d.size()]);
        }
        std::fprintf(stderr, "scale %d, %zu training blocks\n", s + 120, d.size());
    }
    dict.save(argv[2]);
}
