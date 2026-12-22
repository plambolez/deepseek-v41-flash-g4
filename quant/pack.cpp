// Build a temporary aligned CPU experiment. This is not a Basalt model file.
// On C4N, each group of four adjacent layers uses all four NUMA nodes.
#include "c4n.hpp"
#include "packed.hpp"
#include "search.hpp"
#include <memory>
#include <numeric>
using namespace mx;
using namespace mx::search;
using namespace mx::c4n;
constexpr int matrices = 3 * experts;
constexpr uint64_t align256(uint64_t n) { return (n + 255) & ~255ULL; }

struct Output {
    std::string name;
    uint64_t offsets[matrices + 1]{};
    uint8_t* data = nullptr;
    explicit Output(const std::string& path) : name(path) {
        if (std::filesystem::exists(name)) throw std::runtime_error("use a new run directory");
    }
    void open_layer() {
        offsets[0] = align256(sizeof(offsets));
        std::partial_sum(offsets, offsets + matrices + 1, offsets);
        int fd = open((name + ".part").c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0 || ftruncate(fd, offsets[matrices])) throw std::runtime_error("create pack");
        void* p = mmap(nullptr, offsets[matrices], PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("map pack");
        data = static_cast<uint8_t*>(p);
        std::memcpy(data, offsets, sizeof(offsets));
    }
    void finish() {
        if (std::memcmp(data, offsets, sizeof(offsets))) std::abort();
        munmap(data, offsets[matrices]);
        std::filesystem::rename(name + ".part", name);
    }
    void write(int idx, const Packed& m) const {
        if (offsets[idx + 1] - offsets[idx] != align256(m.bytes())) std::abort();
        uint8_t* dst = data + offsets[idx];
        auto copy = [&](const auto& v) {
            size_t bytes = v.size() * sizeof(v[0]);
            if (bytes) {
                std::memcpy(dst, v.data(), bytes);
                if (std::memcmp(dst, v.data(), bytes)) std::abort();
                dst += bytes;
            }
        };
        copy(m.payload);
        copy(m.tags);
        copy(m.starts);
        copy(m.literals);
    }
};

// Check the packed reconstruction against both the pre-packing reference
// and the source. Compare squared errors to the independent search pass.
uint64_t verify(const Packed& m, const Dictionary& d, const uint8_t* src, const int8_t* ref) {
    uint64_t loss = 0;
    uint32_t next = 0;
    for (int i = 0; i < blocks; i += 2) {
        if (i % (m.rows * m.width) == 0 && m.starts[i / (m.rows * m.width)] != next) std::abort();
        int8_t v[64];
        uint8_t exps[2];
        m.decode_pair(i, next, d, v, exps);
        if (std::memcmp(v, ref + 32 * i, 64)) std::abort();
        for (int b = 0; b < 2; ++b, src += 17) {
            if (exps[b] != src[0]) std::abort();
            unsigned delta = 0;
            for (int j = 0; j < 16; ++j) {
                int lo = values[src[j + 1] & 15] * units - v[b * 32 + j];
                int hi = values[src[j + 1] >> 4] * units - v[b * 32 + j + 16];
                delta += lo * lo + hi * hi;
            }
            if (m.tags[i + b] == 127) {
                if (delta) std::abort();
            } else
                loss += delta << (2 * (exps[b] - 120));
        }
    }
    if (next * 5 != m.literals.size() || m.starts.back() != next) std::abort();
    return loss;
}

int main(int argc, char** argv) {
    if (argc != 6) throw std::runtime_error("pack DIRECTORY BOOKS OUTPUT FIRST_QUAD QUADS");
    Dictionary d(argv[2]);
    Search search(d);
    const int first = std::stoi(argv[4]), end = first + std::stoi(argv[5]);
    if (first < 0 || first >= end || end > layers / 4) std::abort();
    std::filesystem::create_directories(argv[3]);
    for (int q = first; q < end; ++q) {
        auto t = omp_get_wtime();
        std::unique_ptr<Layer> in[4];
        std::unique_ptr<Output> out[4];
        std::unique_ptr<uint8_t[]> tags[4];
        uint64_t checks[4][matrices]{}, raw[4][matrices]{};
        for (int j = 0; j < 4; ++j) {
            in[j] = std::make_unique<Layer>(argv[1], 4 * q + j);
            out[j] = std::make_unique<Output>(layer_name(argv[3], 4 * q + j));
            tags[j] = std::make_unique_for_overwrite<uint8_t[]>(matrices * blocks);
        }
#pragma omp parallel
        {
            int id = omp_get_thread_num();
            int nt = omp_get_num_threads();
            if (nt != 96 && nt != 192) std::abort();
            pin(id);
            int node = (id % 96) / 24, local = id % 24 + (id / 96) * 24;
            int n = matrices / (nt / 4), begin = local * n;
            auto& w = *out[node];
            for (int k = begin; k < begin + n; ++k) {
                auto p = in[node]->matrix(k / 3, k % 3);
                auto tag = tags[node].get() + k * blocks;
                search.select<vnni>(p, tag, blocks);
                int literals = std::count(tag, tag + blocks, 127);
                raw[node][k] = literals;
                int groups = (k % 3 == 2 ? N : F) / Scales::rows;
                w.offsets[k + 1] = align256(13 * blocks + 4 * (groups + 1) + 5 * literals);
            }
#pragma omp barrier
            if (local == 0) w.open_layer();
#pragma omp barrier
            std::vector<int8_t> ref;
            for (int k = begin; k < begin + n; ++k) {
                auto p = in[node]->matrix(k / 3, k % 3);
                Packed m(p, k % 3 == 2 ? F : N, d, ref, UINT32_MAX, tags[node].get() + k * blocks);
                w.write(k, m);
                checks[node][k] = verify(m, d, p, ref.data());
            }
        }
        double elapsed = omp_get_wtime() - t;
        for (int j = 0; j < 4; ++j) {
            auto& w = *out[j];
            auto counts = pages(w.name + ".part");
            w.finish();
            auto sum = [](const auto& a) { return std::accumulate(std::begin(a), std::end(a), 0ULL); };
            std::printf("{\"layer\":%d,\"bytes\":%llu,\"loss\":%llu,\"escaped\":%llu,\"local_pages\":%lld,"
                        "\"pages\":%llu,\"quad_s\":%.6f}\n",
                        4 * q + j, (unsigned long long)w.offsets[matrices], sum(checks[j]), sum(raw[j]), counts[j],
                        sum(counts), elapsed);
        }
        std::fflush(stdout);
    }
}
