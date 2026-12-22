#include "vq.hpp"

void profile(const char* root, Profile& total) {
    auto part = std::make_unique<Profile[]>(192);
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> inputs[4];
        for (int j = 0; j < 4; ++j) inputs[j] = std::make_unique<Layer>(root, 4 * q + j);
#pragma omp parallel num_threads(192)
        {
            if (omp_get_num_threads() != 192) std::abort();
            int id = omp_get_thread_num();
            c4n::pin(id);
            int k = id % 24 + (id / 96) * 24;
            auto p = inputs[(id % 96) / 24]->matrix(k / 3, k % 3);
            for (int i = 0; i < blocks; ++i, p += 17) {
                int s = bucket(p);
                if (s < 0) continue;
                for (int j = 1; j <= 16; j += 2) ++part[id][s][p[j] + 256 * p[j + 1]];
            }
        }
    }
    for (int s = 0; s < books; ++s)
        for (int key = 0; key < codes; ++key) {
            int canonical = key;
            for (int j = 0; j < 4; ++j)
                if (((key >> (4 * j)) & 15) == 8) canonical -= 8 << (4 * j);
            for (int id = 0; id < 192; ++id) total[s][canonical] += part[id][s][key];
        }
}

struct Totals {
    uint64_t loss12 = 0, loss13 = 0, mixed = 0, escaped = 0;
    void eval(const uint8_t* p, const std::vector<Codebook>& c) {
        for (int i = 0; i < blocks; ++i, p += 17) {
            int s = bucket(p);
            if (s < 0) {
                ++escaped;
                continue;
            }
            unsigned shift = s == 2 ? 2 : 0;
            for (int j = 1; j <= 16; j += 2) {
                int key = p[j] + 256 * p[j + 1];
                auto a = c[2 * s].error[key] << shift;
                auto b = c[2 * s + 1].error[key] << shift;
                loss12 += a;
                loss13 += b;
                mixed += j < 5 ? a : b;
            }
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) throw std::runtime_error("vq DIRECTORY OUTPUT_DICTIONARIES [spread]");
    auto h = std::make_unique<Profile>();
    profile(argv[1], *h);
    std::vector<Codebook> c;
    std::ofstream out(argv[2], std::ios::binary);
    for (int s = 0; s < books; ++s)
        for (int k : {4096, 8192}) {
            c.emplace_back(k);
            c.back().train((*h)[s], argc == 4);
            out.write((const char*)c.back().entries.data(), k * 4);
            std::fprintf(stderr, "trained %d/%d\n", s, k);
        }
    out.close();
    if (!out) std::abort();
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> in[4];
        for (int j = 0; j < 4; ++j) in[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
        std::vector<Totals> result(4 * experts * 3);
#pragma omp parallel num_threads(192)
        {
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + id / 96 * 24;
            for (int k = local; k < experts * 3; k += 48)
                result[node * experts * 3 + k].eval(in[node]->matrix(k / 3, k % 3), c);
        }
        for (int i = 0; i < 4 * experts * 3; ++i) {
            const auto& r = result[i];
            std::printf("%d,%d,%d,%llu,%llu,%llu,%llu\n", q * 4 + i / (3 * experts), i / 3 % experts, i % 3,
                        (unsigned long long)r.loss12, (unsigned long long)r.loss13, (unsigned long long)r.mixed,
                        (unsigned long long)r.escaped);
        }
        std::fflush(stdout);
    }
    return 0;
}
