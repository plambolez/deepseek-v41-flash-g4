// Evaluate every block, with separate totals for training experts and held-out experts.
// Cost is measured in squared integer units of 2^-11 (E8M0 120, E2M1 * 16).
#include "books.hpp"
#include <chrono>
#include <sstream>
#include <numeric>
using namespace mx;

struct Result {
    uint64_t energy = 0, fixed = 0, adaptive = 0, escaped = 0;
    // Exact aggregate per error bin enables offline selection of blocks to keep native.
    static constexpr int bins = 1024;
    struct Bin {
        uint64_t n = 0, sum = 0;
    };
    std::array<Bin, bins> errors{};

    void score(const uint8_t* src, const Dictionary& d) {
        Hist by_scale[12]{};
        for (int i = 0; i < blocks; ++i, src += 17) {
            unsigned s = src[0];
            if (s < 116 || s > 127) std::abort();
            auto h = histogram(src);
            for (int j = 0; j < 16; ++j) by_scale[s - 116][j] += h[j];
            if (s != 120 && s != 121) {
                ++escaped;
                continue;
            }
            auto c = d.tab[s - 120].choose(h);
            unsigned shift = 2 * (s - 120);
            unsigned loss = c.loss << shift;
            fixed += c.fixed << shift;
            adaptive += loss;
            auto& bin = errors[std::min<unsigned>(loss / 16, bins - 1)];
            ++bin.n;
            bin.sum += loss;
        }
        // Keep 8 extra bits in the denominator to include even the smallest scale.
        for (int s = 0; s < 12; ++s)
            for (int j = 0; j < 16; ++j) {
                int v = units * values[j];
                energy += (uint64_t(by_scale[s][j]) * v * v) << (2 * s);
            }
    }

    void merge(const Result& r) {
        energy += r.energy;
        fixed += r.fixed;
        adaptive += r.adaptive;
        escaped += r.escaped;
        for (int j = 0; j < bins; ++j) {
            errors[j].n += r.errors[j].n;
            errors[j].sum += r.errors[j].sum;
        }
    }

    void save(int l, int m, int begin, int end) const {
        std::ostringstream line;
        line << "{\"layer\":" << l << ",\"role\":" << m << ",\"first\":" << begin << ",\"end\":" << end
             << ",\"energy256\":" << energy << ",\"fixed\":" << fixed << ",\"adaptive\":" << adaptive
             << ",\"escaped\":" << escaped << ",\"hist\":[";
        bool first = true;
        for (int j = 0; j < bins; ++j)
            if (errors[j].n) {
                if (!first) line << ',';
                line << '[' << j << ',' << errors[j].n << ',' << errors[j].sum << ']';
                first = false;
            }
        line << "]}";
        std::puts(line.str().c_str());
    }
};

int main(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("score DIRECTORY BOOKS LAYER...");
    Dictionary d(argv[2]);
    for (int i = 3; i < argc; ++i) {
        int l = std::stoi(argv[i]);
        auto t = std::chrono::steady_clock::now();
        Layer layer(argv[1], l);
        std::vector<Result> results(experts * 3);
#pragma omp parallel for schedule(dynamic)
        for (int k = 0; k < experts * 3; ++k) results[k].score(layer.matrix(k / 3, k % 3), d);
        for (int m = 0; m < 3; ++m) {
            for (int start : {0, 16}) {
                int end = start == 0 ? 16 : experts;
                Result total;
                for (int e = start; e < end; ++e) total.merge(results[e * 3 + m]);
                total.save(l, m, start, end);
            }
        }
        std::fflush(stdout);
        std::fprintf(stderr, "layer %d %.3fs\n", l,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    }
}
