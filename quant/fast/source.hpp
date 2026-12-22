#pragma once
#include "../../basalt/src/fmx/gpu.hpp"
#include "../../basalt/src/fmx/host.hpp"
#include <filesystem>
#include <cstdio>
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace fastmx;
constexpr int layers = 40, experts = 384;
constexpr uint64_t layer_bytes = uint64_t(bytes) * experts;
using Placement = std::array<std::array<uint8_t, experts>, layers>;

static std::string name(int l) {
    return (l < 10 ? "0" : "") + std::to_string(l);
}

struct Input {
    const uint8_t* src;
    int fd;
    Input(const fs::path& input, int l) {
        bool file = fs::is_regular_file(input);
        auto path = file ? input : input / name(l);
        uint64_t base = file ? 14680064 + layer_bytes * l : 0;
        require(fs::file_size(path) == (file ? 288792511757ull : layer_bytes));
        fd = open(path.c_str(), O_RDONLY);
        require(fd >= 0);
        src = static_cast<uint8_t*>(mmap(nullptr, layer_bytes, PROT_READ, MAP_PRIVATE, fd, base));
        require(src != MAP_FAILED);
        if (file) madvise(const_cast<uint8_t*>(src), layer_bytes, MADV_SEQUENTIAL);
    }
    const uint8_t* operator[](int e) const { return src + uint64_t(e) * bytes; }
    ~Input() {
        munmap(const_cast<uint8_t*>(src), layer_bytes);
        close(fd);
    }
};

inline Placement placement(fs::path path, int homes) {
    Placement result{};
    std::ifstream in(path, std::ios::binary);
    if (!homes) {
        // Explicit 40x384 byte matrix, 0 compact CPU, 1 GPU, 2 dense CPU, 3 paired CPU for DMA.
        for (auto& row : result)
            for (auto& value : row) {
                int x = in.get();
                require(x >= 0 && x <= 3);
                value = x;
            }
        require(in.peek() == EOF);
    } else {
        require(homes > 0 && homes < experts);
        uint32_t h[5];
        require(in.read(reinterpret_cast<char*>(h), 20) && h[1] == layers && h[2] == experts &&
                h[4] == layers * experts);
        int rank[layers]{};
        Placement seen{};
        for (int i = 0; i < layers * experts; ++i) {
            uint16_t a[2];
            require(bool(in.read(reinterpret_cast<char*>(a), 4)));
            int l = a[0], e = a[1];
            require(l < layers && e < experts && !seen[l][e]);
            seen[l][e] = true;
            result[l][e] = rank[l]++ < homes;
        }
    }
    return result;
}

static void fit(Coder& coder, const fs::path& input, int count) {
    // Spread training over positions and roles. Fixed selection makes builds
    // byte-identical across machines and independent of worker count.
    const auto empty = coder;
    for (int l = 0; l < count; l += 7) {
        Input layer(input, l);
        std::vector<Coder> partial(omp_get_max_threads(), empty);
#pragma omp parallel for schedule(dynamic)
        for (int e = 0; e < experts; e += 12)
            partial[omp_get_thread_num()].train(layer[e]);
        for (auto& p : partial)
            for (int c = 0; c < 3; ++c)
                for (int j = 0; j < 256; ++j)
                    coder.hist[c][j] += p.hist[c][j];
    }
    coder.finish();
}
