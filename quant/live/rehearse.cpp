#include "cache.hpp"
#include "../c4n.hpp"
#include <chrono>
#include <vector>
#include <numeric>
using namespace trial;

// Preflight the exact same CPU representation as the G4 probe. The hot
// experts will stay native, so only check the compressed complement here.
int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) throw std::runtime_error("rehearse DIR TABLES PROFILE GPU_HOMES [exact]");
    auto model = read_model(argv[2], argc == 5);
    int homes = std::stoi(argv[4]);
    std::ifstream in(argv[3], std::ios::binary);
    uint32_t h[5];
    if (!in.read((char*)h, sizeof(h)) || h[1] != layers || h[2] != experts || h[4] != num) std::abort();
    int ranks[layers]{};
    bool gpu[num]{};
    for (int k = 0; k < num; ++k) {
        uint16_t pair[2];
        if (!in.read((char*)pair, 4) || pair[0] >= layers || pair[1] >= experts) std::abort();
        gpu[pair[0] * experts + pair[1]] = ranks[pair[0]]++ < homes;
    }
    auto data = std::make_unique<Encoded[]>(3 * num);
    for (int q = 0; q < 10; ++q) {
        auto t = omp_get_wtime();
        std::unique_ptr<Layer> inputs[4];
        for (int j = 0; j < 4; ++j) inputs[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
#pragma omp parallel num_threads(192)
        {
            if (omp_get_num_threads() != 192) std::abort();
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + id / 96 * 24;
            for (int k = local; k < 3 * experts; k += 48) {
                int i = (4 * q + node) * 3 * experts + k;
                if (gpu[i / 3]) continue;
                auto p = inputs[node]->matrix(k / 3, k % 3);
                data[i].build(p, k % 3, model);
                data[i].verify(p, model, k % 3);
            }
        }
        unsigned long long bytes = 0;
        for (int k = q * 4 * experts * 3; k < (q + 1) * 4 * experts * 3; ++k) bytes += data[k].bytes.size();
        std::printf("{\"quad\":%d,\"bytes\":%llu,\"s\":%.6f}\n", q, bytes, omp_get_wtime() - t);
        std::fflush(stdout);
    }
    std::ifstream f("/proc/self/status");
    for (std::string line; std::getline(f, line);)
        if (line.starts_with("RssAnon") || line.starts_with("VmHWM") || line.starts_with("VmSwap"))
            std::fprintf(stderr, "%s\n", line.c_str());
}
