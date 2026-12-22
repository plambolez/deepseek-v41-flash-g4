// Exact byte costs for price-constrained expert placement. No sample extrapolation.
#include "source.hpp"

int main(int argc, char** argv) {
    if (argc != 5) throw std::invalid_argument("catalog MODEL WIDTH LENGTH BITS");
    Coder coder(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
    fit(coder, argv[1], layers);
    auto start = omp_get_wtime();
    for (int l = 0; l < layers; ++l) {
        Input layer(argv[1], l);
        std::array<std::array<unsigned, 3>, experts> sizes;
#pragma omp parallel
        {
            std::vector<uint8_t> restored(bytes);
#pragma omp for schedule(dynamic)
            for (int e = 0; e < experts; ++e) {
                auto p = layer[e];
                for (int i = 0; i < 3; ++i) {
                    auto b = i == 0 ? host_pack(p) : i == 1 ? coder.pack(p) : host_pack_dense(p);
                    if (i == 1)
                        gpu_verify(b.data(), b.size(), coder.tables, p);
                    else {
                        require(host_valid(b.data(), b.size()));
                        host_unpack(b.data(), restored.data());
                        require(!std::memcmp(p, restored.data(), bytes));
                    }
                    sizes[e][i] = (b.size() + 255) & ~size_t(255);
                }
            }
        }
        for (int e = 0; e < experts; ++e)
            std::printf("%d,%d,%u,%u,%u\n", l, e, sizes[e][0], sizes[e][1], sizes[e][2]);
        std::fflush(stdout);
        std::fprintf(stderr, "verified %d layers in %.3f s\n", l + 1, omp_get_wtime() - start);
    }
}
