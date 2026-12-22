// Test whether a small context or a majority of low-alphabet blocks could
// get us to the memory budget without changing decoded numerical values.
#include "c4n.hpp"
#include <memory>
#include <bit>
using namespace mx;

struct Pattern {
    uint64_t count[3][33][8]{}; // main exponent, number of half-integer values, magnitude
    uint64_t distinct[16]{};
    uint64_t changed[33]{};
    void scan(const uint8_t* src) {
        for (int i = 0; i < blocks; ++i, src += 17) {
            unsigned mask = 0;
            int hist[8]{};
            for (int k = 1; k <= 16; ++k) {
                unsigned x = src[k] & 15, y = src[k] >> 4;
                mask |= (1u << x) | (1u << y);
                ++hist[x & 7];
                ++hist[y & 7];
            }
            if (mask & 256) mask = (mask & ~256u) | 1;
            ++distinct[std::popcount(mask)];
            int s = src[0] == 120 ? 0 : src[0] == 121 ? 1 : 2;
            int n = hist[1] + hist[3];
            ++changed[s == 0 ? n : 0];
            for (int j = 0; j < 8; ++j) count[s][n][j] += hist[j];
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 2) throw std::runtime_error("patterns DIRECTORY");
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> input[4];
        for (int j = 0; j < 4; ++j) input[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
        std::array<Pattern, 192> partial{};
#pragma omp parallel num_threads(192)
        {
            if (omp_get_num_threads() != 192) std::abort();
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + (id / 96) * 24;
            for (int k = local; k < experts * 3; k += 48) partial[id].scan(input[node]->matrix(k / 3, k % 3));
        }
        Pattern total;
        for (const auto& p : partial) {
            for (int s = 0; s < 3; ++s)
                for (int n = 0; n <= 32; ++n)
                    for (int j = 0; j < 8; ++j) total.count[s][n][j] += p.count[s][n][j];
            for (int k = 0; k <= 32; ++k) total.changed[k] += p.changed[k];
            for (int k = 0; k < 16; ++k) total.distinct[k] += p.distinct[k];
        }
        auto dump = [](const auto& a) {
            bool first = true;
            for (auto v : a) {
                std::printf("%s%llu", first ? "" : ",", (unsigned long long)v);
                first = false;
            }
        };
        std::printf("{\"quad\":%d,\"distinct\":[", q);
        dump(total.distinct);
        std::printf("],\"changed\":[");
        dump(total.changed);
        std::printf("],\"counts\":[");
        for (int s = 0; s < 3; ++s)
            for (int n = 0; n <= 32; ++n) {
                std::printf("%s[", s || n ? "," : "");
                dump(total.count[s][n]);
                std::printf("]");
            }
        std::puts("]}");
        std::fflush(stdout);
    }
}
