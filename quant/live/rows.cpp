// Verify the exact CPU row kernel after entropy decoding, including the
// sign of zero normalization, on every matrix and one deterministic Q8 input.
#include "cache.hpp"
#include "../c4n.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include <random>
using namespace trial;
struct Block {
    uint16_t scale;
    int8_t a[32];
};
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    auto model = read_model(argv[2], true);
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> inputs[4];
        for (int j = 0; j < 4; ++j) inputs[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
        unsigned long long checked = 0;
#pragma omp parallel num_threads(192) reduction(+ : checked)
        {
            int id = omp_get_thread_num();
            if (omp_get_num_threads() != 192) std::abort();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + id / 96 * 24;
            Block q8[N / 32];
            std::mt19937 rng(id + q * 192);
            for (auto& b : q8) {
                b.scale = uint16_t((rng() % 4096) + 0x2000);
                for (auto& v : b.a) v = int(rng() % 255) - 127;
            }
            const void* act = q8;
            std::vector<uint8_t> dst(matrix_bytes);
            for (int k = local; k < experts * 3; k += 48) {
                auto p = inputs[node]->matrix(k / 3, k % 3);
                const int cols = k % 3 == 2 ? F : N;
                const int rows = weights / cols;
                Encoded m;
                m.build(p, k % 3, model);
                for (int j = 0; j < groups(k % 3); ++j) m.decode(dst.data() + j * m.length * 17, model, j);
                float y[N], z[N];
                float *a = y, *b = z;
                using basalt::kernels::cpu::mxfp4_512_down_rows;
                mxfp4_512_down_rows(p, cols / 32 * 17, cols, &act, 1, &a, 0, rows);
                mxfp4_512_down_rows(dst.data(), cols / 32 * 17, cols, &act, 1, &b, 0, rows);
                if (std::memcmp(y, z, rows * sizeof(float))) std::abort();
                checked += rows;
            }
        }
        std::printf("{\"quad\":%d,\"bitwise_equal\":%llu}\n", q, checked);
        std::fflush(stdout);
    }
}
