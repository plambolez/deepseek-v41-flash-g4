#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

namespace mx {
constexpr int N = 5120, F = 2304, experts = 384, layers = 40;
constexpr int weights = N * F, blocks = weights / 32, matrix_bytes = blocks * 17;
constexpr int64_t layer_bytes = int64_t(matrix_bytes) * 3 * experts;
// Twice the decoded E2M1 value. A shared exponent e scales these integers by 2^(e-128).
constexpr int values[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
struct Layer {
    const uint8_t* data;
    Layer(const std::string& root, int l) {
        if (l < 0 || l >= layers) throw std::runtime_error("invalid layer");
        std::string file = root + "/" + (l < 10 ? "0" : "") + std::to_string(l);
        if (std::filesystem::file_size(file) != layer_bytes) throw std::runtime_error("bad layer size");
        int fd = open(file.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open layer");
        void* p = mmap(nullptr, layer_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("mmap layer");
        data = static_cast<const uint8_t*>(p);
    }
    Layer(const Layer&) = delete;
    Layer& operator=(const Layer&) = delete;
    ~Layer() { munmap(const_cast<uint8_t*>(data), layer_bytes); }
    const uint8_t* matrix(int expert, int role) const { return data + (3LL * expert + role) * matrix_bytes; }
};
} // namespace mx
