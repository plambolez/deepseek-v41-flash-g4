// Reversible SwiGLU neuron ordering. Preserve complete 32-column down
// blocks; permute gate/up rows and down columns identically inside each.
// The CPU reduction order can still affect floating-point results.
#include "c4n.hpp"
#include "ans.hpp"
#include <memory>
#include <numeric>
using namespace mx;

struct Cost {
    uint64_t original = 0, ordered = 0, ideal = 0;
    uint64_t total_loss = 0, fixed = 0, group = 0, best = 0;
    void measure(const uint8_t* src) {
        const auto* down = src + 2 * matrix_bytes;
        for (int base = 0; base < F; base += 32) {
            // Fixed-stride groups of 8 neurons, with paired gate/up rows.
            // A block without magnitudes .5 or 1.5 has 11 numerical levels.
            // Encode two such values in 7 bits. All other codes stay raw.
            int bytes[32]{}, loss[32]{};
            for (int j = 0; j < 32; ++j)
                for (int m = 0; m < 2; ++m) {
                    auto p = src + m * matrix_bytes + (base + j) * (N / 32) * 17;
                    for (int k = 0; k < N / 32; ++k, p += 17) {
                        int odd = 0;
                        for (int i = 1; i <= 16; ++i) odd += ((p[i] & 5) == 1) + ((p[i] & 80) == 16);
                        bytes[j] += (odd == 0 ? 14 : 16);
                        if (p[0] == 120) loss[j] += odd;
                    }
                }
            // 'near' rounds only the half-integers in blocks with exponent 120.
            // In its integer units each changed value contributes one squared unit.
            for (int row = 0; row < N; ++row) {
                auto p = down + (row * (F / 32) + base / 32) * 17;
                if (*p == 120)
                    for (int j = 0; j < 16; ++j) {
                        loss[j] += (p[j + 1] & 5) == 1;
                        loss[j + 16] += (p[j + 1] & 80) == 16;
                    }
            }
            ideal += std::accumulate(bytes, bytes + 32, 0);
            for (int j = 0; j < 32; j += 8) original += 8 * *std::max_element(bytes + j, bytes + j + 8);
            std::sort(bytes, bytes + 32);
            for (int j = 7; j < 32; j += 8) ordered += 8 * bytes[j];

            // Same 8/32 lanes at full precision. Compare a fixed choice, the
            // best contiguous eight-lane group, and an arbitrary permutation.
            int maximum = 0;
            for (int j = 0; j < 32; j += 8) {
                int sum = std::accumulate(loss + j, loss + j + 8, 0);
                if (j == 0) fixed += sum;
                maximum = std::max(maximum, sum);
                total_loss += sum;
            }
            group += maximum;
            std::sort(loss, loss + 32);
            best += std::accumulate(loss + 24, loss + 32, 0);
        }
    }
};
int main(int argc, char** argv) {
    if (argc != 2) throw std::runtime_error("order DIRECTORY");
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> in[4];
        for (int j = 0; j < 4; ++j) in[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
        std::array<Cost, 192> partial{};
#pragma omp parallel num_threads(192)
        {
            if (omp_get_num_threads() != 192) std::abort();
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + (id / 96) * 24;
            for (int k = local; k < experts; k += 48) partial[id].measure(in[node]->matrix(k, 0));
        }
        auto sum = [&](auto field) {
            unsigned long long z = 0;
            for (auto& c : partial) z += c.*field;
            return z;
        };
        std::printf("{\"quad\":%d,\"original\":%llu,\"ordered\":%llu,\"ideal\":%llu,\"loss\":%llu,"
                    "\"fixed\":%llu,\"group\":%llu,\"best\":%llu}\n",
                    q, sum(&Cost::original), sum(&Cost::ordered), sum(&Cost::ideal), sum(&Cost::total_loss),
                    sum(&Cost::fixed), sum(&Cost::group), sum(&Cost::best));
        std::fflush(stdout);
    }
}
