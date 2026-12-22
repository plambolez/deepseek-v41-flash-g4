// Second process. Read the stored image via its offsets; independently
// unpack the rANS states without calling the AVX encoder or SIMD decoder.
#include "cache.hpp"
#include "../c4n.hpp"
using namespace trial;
void check(const uint8_t* src, const uint8_t* p, size_t n, int role, const Model& m) {
    auto u32 = [](const uint8_t* p) {
        uint32_t x;
        std::memcpy(&x, p, 4);
        return x;
    };
    int g = groups(role), len = size_per(role);
    const auto* states = p + 4 * (g + 1);
    const auto* bits = states + 132 * g;
    const auto* flag = bits + blocks / 8;
    const auto* patch = flag + blocks / 8;
    const auto* stream = patch + u32(p + 4 * g) * 2;
    if (stream > p + n) std::abort();
    size_t previous = 0;
    for (int j = 0; j < g; ++j) {
        uint8_t exps[Scales::rows * N / 32];
        for (int k = 0; k < len; ++k) exps[k] = 120 + ((bits[(j * len + k) / 8] >> (k % 8)) & 1);
        for (unsigned t = u32(p + 4 * j); t < u32(p + 4 * j + 4); ++t) {
            unsigned word = patch[t * 2] + 256 * patch[t * 2 + 1];
            if ((word >> 4) >= unsigned(len)) std::abort();
            exps[word >> 4] = 116 + (word & 15);
        }
        uint32_t x[32];
        std::memcpy(x, states + 132 * j, 128);
        size_t start = u32(states + 132 * j + 128);
        const uint8_t* a = stream + start * 2;
        for (int k = 0; k < len; ++k, src += 17) {
            if (exps[k] != src[0]) std::abort();
            const auto& table = m.table(exps[k], flag[(j * len + k) / 8] & (1u << (k % 8)));
            for (int lane = 0; lane < 32; ++lane) {
                unsigned v = x[lane], slot = v % 4096;
                unsigned info = table.decode[slot];
                int sym = info >> 24;
                int q = (src[1 + lane % 16] >> (4 * (lane / 16))) & 15;
                if (values[sym] != values[q] || (m.label == "ctx_exact" && sym != q)) std::abort();
                v = (v / 4096) * table.freq[sym] + slot - table.start[sym];
                if (v < 65536) {
                    if (a + 2 > p + n) std::abort();
                    v = v * 65536 + a[0] + 256 * a[1];
                    a += 2;
                }
                x[lane] = v;
            }
        }
        for (auto v : x)
            if (v != 65536) std::abort();
        if (j ? a != stream + previous * 2 : a > p + n || p + n - a >= 256) std::abort();
        previous = start;
    }
    if (previous != 0) std::abort();
}
int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) return 1;
    auto model = read_model(argv[2], argc == 4);
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> inputs[4];
        const uint64_t* addresses[4];
        size_t lengths[4];
        for (int j = 0; j < 4; ++j) {
            inputs[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
            auto path = c4n::layer_name(argv[3], q * 4 + j);
            int fd = open(path.c_str(), O_RDONLY);
            lengths[j] = std::filesystem::file_size(path);
            void* p = mmap(nullptr, lengths[j], PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (p == MAP_FAILED) std::abort();
            addresses[j] = (const uint64_t*)p;
        }
        int checked = 0;
#pragma omp parallel num_threads(192) reduction(+ : checked)
        {
            if (omp_get_num_threads() != 192) std::abort();
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + id / 96 * 24;
            auto at = addresses[node];
            for (int k = local; k < experts * 3; k += 48) {
                if (at[k] == at[k + 1]) continue;
                if (at[k] % 256 || at[k] > at[k + 1] || at[k + 1] > lengths[node]) std::abort();
                check(inputs[node]->matrix(k / 3, k % 3), (const uint8_t*)at + at[k], at[k + 1] - at[k], k % 3,
                      model);
                ++checked;
            }
        }
        for (int j = 0; j < 4; ++j) munmap((void*)addresses[j], lengths[j]);
        if (checked != 4 * 270 * 3) std::abort();
        std::printf("{\"quad\":%d,\"verified\":%d}\n", q, checked);
        std::fflush(stdout);
    }
}
