// Compare paired and four-weight encodings on actual GPU-ranked experts.
// Keep only size statistics and verify every candidate before reporting it.
#include "source.hpp"
#include <memory>

int main(int argc, char** argv) {
    if (argc < 5) throw std::invalid_argument("sweep MODEL PROFILE samples-per-layer WIDTH-LENGTH-BITS ...");
    fs::path root(argv[1]);
    constexpr int homes = 131;
    auto gpu = placement(argv[2], homes);
    int samples = std::stoi(argv[3]);
    require(0 < samples && samples <= homes - experts / 12);
    std::vector<std::unique_ptr<Input>> source;
    std::vector<const uint8_t*> selected;
    for (int l = 0; l < layers; ++l) {
        source.push_back(std::make_unique<Input>(root, l));
        int n = 0;
        for (int j = 0; j < experts && n < samples; ++j) {
            int e = (j * 73 + l * 47 + 11) % experts;
            if (gpu[l][e] && !(l % 7 == 0 && e % 12 == 0)) {
                selected.push_back((*source.back())[e]);
                ++n;
            }
        }
        require(n == samples);
    }
    for (int i = 4; i < argc; ++i) {
        int w, n, b;
        require(std::sscanf(argv[i], "%d-%d-%d", &w, &n, &b) == 3);
        Coder coder(w, n, b);
        auto start = omp_get_wtime();
        fit(coder, root, layers);
        uint64_t size = 0;
#pragma omp parallel for reduction(+ : size) schedule(dynamic)
        for (size_t j = 0; j < selected.size(); ++j) {
            auto blob = coder.pack(selected[j]);
            gpu_verify(blob.data(), blob.size(), coder.tables, selected[j]);
            size += (blob.size() + 255) & ~size_t(255);
        }
        std::printf("%s %zu %llu %.7f %.5f %.3f\n", argv[i], selected.size(), (unsigned long long)size,
                    double(size) / selected.size() / blocks / 4, double(size) / samples * homes / (1ull << 30),
                    omp_get_wtime() - start);
        std::fflush(stdout);
    }
}
