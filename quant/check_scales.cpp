// Decode and compare every single E8M0 byte. The 16 code bytes remain verbatim.
#include "scales.hpp"
#include <chrono>
using namespace mx;

int main(int argc, char** argv) {
    if (argc < 3) throw std::runtime_error("check_scales DIRECTORY LAYER...");
    for (int i = 2; i < argc; ++i) {
        auto t = std::chrono::steady_clock::now();
        int l = std::stoi(argv[i]);
        Layer layer(argv[1], l);
        long long bytes = 0, patches = 0, mismatches = 0;
#pragma omp parallel for reduction(+ : bytes, patches, mismatches)
        for (int k = 0; k < experts * 3; ++k) {
            auto* p = layer.matrix(k / 3, k % 3);
            Scales scales(p, k % 3 == 2 ? F : N);
            bytes += scales.bytes();
            patches += scales.patch.size();
            int len = scales.width * Scales::rows;
            uint8_t scratch[Scales::rows * N / 32];
            for (int start = 0; start < blocks; start += len) {
                scales.restore(start / len, scratch);
                for (int j = 0; j < len; ++j) mismatches += p[(start + j) * 17] != scratch[j];
            }
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        std::printf("{\"layer\":%d,\"bytes\":%lld,\"patches\":%lld,\"mismatches\":%lld,\"s\":%.6f}\n", l, bytes,
                    patches, mismatches, s);
        std::fflush(stdout);
        if (mismatches) return 1;
    }
}
