// Empirical entropies for explicit lossless symbol models. No coding gain assumed across matrices.
#include "native.hpp"
#include <algorithm>
#include <numeric>
#include <sstream>
#include <vector>
using namespace mx;

template <size_t K> double bits(const std::array<int, K>& hist) {
    double z = std::accumulate(hist.begin(), hist.end(), 0.);
    double sum = 0;
    for (int n : hist)
        if (n) sum += n * std::log2(z / n);
    return sum;
}

std::string profile(const uint8_t* x, int l, int e, int role) {
    std::array<std::array<int, 16>, 256> conditional{};
    std::array<int, 256> by_scale{}, pairs{}, neighbor{};
    std::array<int, 16> codes{};
    int exceptions = 0, wide_rows = 0;
    int width = (role == 2 ? F : N) / 32;
    for (int row = 0; row < blocks / width; ++row) {
        std::array<int, 256> h{};
        int lo = 255, hi = 0;
        for (int b = 0; b < width; ++b, x += 17) {
            int s = x[0];
            if (s == 255) std::abort();
            lo = std::min(lo, s);
            hi = std::max(hi, s);
            ++by_scale[s];
            ++h[s];
            auto& bin = conditional[s];
            for (int j = 1; j <= 16; ++j) {
                ++pairs[x[j]];
                ++bin[x[j] & 15];
                ++bin[x[j] >> 4];
            }
            for (int j = 1; j <= 16; j += 2) {
                ++neighbor[(x[j] & 15) | ((x[j + 1] & 15) << 4)];
                ++neighbor[(x[j] >> 4) | (x[j + 1] & 240)];
            }
        }
        int best = 0;
        for (int s = lo; s <= hi; ++s) best = std::max(best, h[s] + h[s + 1]);
        exceptions += width - best;
        wide_rows += hi - lo > 3;
    }
    double cost = 0;
    std::ostringstream result;
    result.precision(11);
    result << "{\"layer\":" << l << ",\"expert\":" << e << ",\"role\":" << role << ",\"scales\":{";
    bool first = true;
    for (int s = 0; s < 255; ++s)
        if (by_scale[s]) {
            if (!first) result << ',';
            first = false;
            result << '"' << s << "\":[";
            for (int j = 0; j < 16; ++j) {
                codes[j] += conditional[s][j];
                if (j) result << ',';
                result << conditional[s][j];
            }
            result << ']';
            cost += bits(conditional[s]);
        }
    result << "},\"H_code\":" << bits(codes) / weights << ",\"H_scale\":" << bits(by_scale) / weights
           << ",\"H_code_given_scale\":" << cost / weights << ",\"H_pair16\":" << bits(pairs) / weights
           << ",\"H_pair1\":" << bits(neighbor) / weights << ",\"exceptions\":" << exceptions
           << ",\"wide_rows\":" << wide_rows;
    codes[0] += codes[8];
    codes[8] = 0;
    result << ",\"H_merge_zero\":" << bits(codes) / weights << '}';
    return result.str();
}

int main(int argc, char** argv) {
    if (argc < 3) throw std::runtime_error("profile DIRECTORY LAYER...");
    for (int i = 2; i < argc; ++i) {
        int l = std::stoi(argv[i]);
        Layer layer(argv[1], l);
        std::vector<std::string> results(experts * 3);
#pragma omp parallel for schedule(dynamic)
        for (int k = 0; k < experts * 3; ++k) results[k] = profile(layer.matrix(k / 3, k % 3), l, k / 3, k % 3);
        for (const auto& r : results) std::puts(r.c_str());
        std::fflush(stdout);
    }
}
