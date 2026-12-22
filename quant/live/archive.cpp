// Emit one guest-local shard per layer. Matrix streams are 256-byte
// aligned, GPU homes have zero length. Keep one map of offsets per shard.
#include "archive_layout.hpp"
#include "../c4n.hpp"
using namespace trial;
int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) throw std::runtime_error("archive DIR TABLES PROFILE GPU_HOMES OUT [exact]");
    auto model = read_model(argv[2], argc == 6);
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
    if (!std::filesystem::create_directories(argv[5])) throw std::runtime_error("need a fresh archive directory");
    for (int q = 0; q < 10; ++q) {
        auto t = omp_get_wtime();
        std::unique_ptr<Layer> inputs[4];
        std::unique_ptr<Encoded[]> data[4];
        Shard files[4];
        for (int j = 0; j < 4; ++j) {
            inputs[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
            data[j] = std::make_unique<Encoded[]>(count_m);
        }
#pragma omp parallel num_threads(192)
        {
            if (omp_get_num_threads() != 192) std::abort();
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + id / 96 * 24;
            int layer = q * 4 + node;
            auto& w = files[node];
            for (int k = local; k < count_m; k += 48) {
                if (gpu[layer * experts + k / 3]) continue;
                auto p = inputs[node]->matrix(k / 3, k % 3);
                auto& m = data[node][k];
                m.build(p, k % 3, model);
                m.verify(p, model, k % 3);
                w.offsets[k + 1] = aligned(m.bytes.size());
            }
#pragma omp barrier
            if (!local) w.create(c4n::layer_name(argv[5], layer) + ".part");
#pragma omp barrier
            for (int k = local; k < count_m; k += 48) {
                auto& buf = data[node][k].bytes;
                if (buf.empty()) continue;
                auto* p = w.addr + w.offsets[k];
                std::memcpy(p, buf.data(), buf.size());
                if (std::memcmp(p, buf.data(), buf.size())) std::abort();
            }
        }
        auto elapsed = omp_get_wtime() - t;
        for (int j = 0; j < 4; ++j) {
            auto path = c4n::layer_name(argv[5], q * 4 + j);
            auto& w = files[j];
            if (std::memcmp(w.addr, w.offsets, sizeof(w.offsets))) std::abort();
            munmap(w.addr, w.offsets[count_m]);
            std::filesystem::rename(path + ".part", path);
            std::printf("{\"layer\":%d,\"bytes\":%llu,\"s\":%.5f}\n", 4 * q + j,
                        (unsigned long long)w.offsets[count_m], elapsed);
        }
        std::fflush(stdout);
    }
}
