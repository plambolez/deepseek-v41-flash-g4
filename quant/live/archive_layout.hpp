#pragma once
#include "cache.hpp"
#include <numeric>

namespace trial {
constexpr int count_m = experts * 3;
constexpr uint64_t aligned(uint64_t n) { return (n + 255) & ~255ULL; }
struct Shard {
    uint64_t offsets[count_m + 1]{};
    uint8_t* addr = nullptr;
    void create(const std::string& path) {
        offsets[0] = aligned(sizeof(offsets));
        std::partial_sum(offsets, offsets + count_m + 1, offsets);
        int fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0 || ftruncate(fd, offsets[count_m])) std::abort();
        addr = (uint8_t*)mmap(nullptr, offsets[count_m], PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (addr == MAP_FAILED) std::abort();
        std::memcpy(addr, offsets, sizeof(offsets));
    }
};
} // namespace trial
