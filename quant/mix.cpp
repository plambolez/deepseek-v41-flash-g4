// At equal byte price, retain native blocks with the most avoidable error.
// Use trained four-weight tables to compare 12 and 13 bits per tuple with
// a 16-bit exact tuple. Three bits/32 weights identify one of 6 tables,
// an exact common exponent (extra scale bit), or an exact rare exponent.
#include "vq.hpp"

using Bag = std::array<std::array<uint64_t, 3>, 256>;
struct Curve {
    Bag points{};
    void eval(const uint8_t* p, const std::vector<Codebook>& c) {
        for (int i = 0; i < blocks; ++i, p += 17) {
            int s = bucket(p);
            if (s < 0) continue;
            unsigned a = 0, b = 0;
            for (int j = 1; j <= 16; j += 2) {
                int key = p[j] + 256 * p[j + 1];
                a += c[2 * s].error[key];
                b += c[2 * s + 1].error[key];
            }
            if (s == 2) {
                a *= 4;
                b *= 4;
            }
            for (unsigned j = 0; j < points.size(); ++j) {
                // Prices per extra byte, each bin is an independent choice.
                unsigned price = j * 8;
                if (a <= b + price && a <= 4 * price) {
                    points[j][0]++;
                    points[j][2] += a;
                } else if (b <= 3 * price) {
                    points[j][1]++;
                    points[j][2] += b;
                }
            }
        }
    }
};
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    std::ifstream in(argv[2], std::ios::binary);
    std::vector<Codebook> c;
    for (int s = 0; s < 3; ++s)
        for (int size : {4096, 8192}) {
            c.emplace_back(size);
            if (!in.read((char*)c.back().entries.data(), size * 4)) std::abort();
            c.back().assign(Counts{}, true);
        }
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> inputs[4];
        for (int j = 0; j < 4; ++j) inputs[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
        std::array<Curve, 192> partial{};
#pragma omp parallel num_threads(192)
        {
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + id / 96 * 24;
            for (int k = local + 16 * 3; k < experts * 3; k += 48)
                partial[id].eval(inputs[node]->matrix(k / 3, k % 3), c);
        }
        for (int price = 0; price < 256; ++price) {
            unsigned long long a = 0, b = 0, cost = 0;
            for (auto& r : partial) {
                a += r.points[price][0];
                b += r.points[price][1];
                cost += r.points[price][2];
            }
            std::printf("%d,%d,%llu,%llu,%llu\n", q, price * 8, a, b, cost);
        }
        std::fflush(stdout);
    }
}
