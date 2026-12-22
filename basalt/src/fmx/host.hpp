#pragma once
// 1214 CPU expert layout. Four consecutive 17-byte blocks form 64 bytes:
// each low nibble is a weight from blocks 0,1 in Q8 activation order, each
// high nibble from 2,3. A one-bit scale plane is patched every 16 rows.
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fastmx {
namespace host {
constexpr int N = 5120, F = 2304, matrix = N * F / 32, total = 3 * matrix, native_bytes = 17 * total;
constexpr int rows = 16, gu_group = rows * N / 32, down_group = rows * F / 32;
constexpr int gu_groups = F / rows, groups = 2 * gu_groups + N / rows;
constexpr uint32_t magic = 0x31555043; // CPU1, little endian
constexpr int codes = 64, flags = codes + total * 16, starts = flags + total / 8;
constexpr int patches = starts + (groups + 1) * 4;
static_assert(N % 128 == 0 && F % 128 == 0 && gu_group < 4096 && down_group < 4096);

inline uint32_t get32(const uint8_t* src) {
    uint32_t x;
    std::memcpy(&x, src, 4);
    return x;
}
inline void put32(uint8_t* dst, uint32_t x) { std::memcpy(dst, &x, 4); }
inline uint16_t get16(const uint8_t* src) {
    uint16_t x;
    std::memcpy(&x, src, 2);
    return x;
}
inline int group_start(int g) {
    return g < 2 * gu_groups ? g * gu_group : 2 * matrix + (g - 2 * gu_groups) * down_group;
}
inline int group_for(int block) {
    return block < 2 * matrix ? block / gu_group : 2 * gu_groups + (block - 2 * matrix) / down_group;
}
inline uint32_t offset(const uint8_t* b, int g, int dir = starts) { return get32(b + dir + 4 * g); }
inline uint32_t aligned(uint32_t n) { return (n + 63u) & ~63u; }

// One byte per pair, low and high nibbles give the exponents minus 116.
// The dot uses this byte directly as the scale-vector table index.
template <int plane = flags>
inline void scales(const uint8_t* b, int g, uint8_t* out) {
    int first = group_start(g), count = group_start(g + 1) - first;
    const auto* src = b + plane + first / 8;
    constexpr int dir = plane + total / 8;
    for (int i = 0; i < count / 8; ++i) {
        uint32_t v = src[i];
        v = (v | v << 12) & 0x000f000fu;
        v = (v | v << 6) & 0x03030303u;
        v = (v | v << 3) & 0x11111111u;
        put32(out + 4 * i, v | 0x44444444u);
    }
    const auto end = offset(b, g + 1, dir);
    for (auto k = offset(b, g, dir); k < end; k += 2) {
        auto p = get16(b + k);
        int shift = (p & 16) ? 4 : 0;
        auto& dst = out[p >> 5];
        dst = (dst & ~(15 << shift)) | ((p & 15) << shift);
    }
}

// Involution on the nibbles of two unaligned 16-byte tiles. Load both
// before writing any output so compilers can vectorize across all 16 bytes.
inline void zip(const uint8_t* a, const uint8_t* b, uint8_t* low, uint8_t* high) {
    constexpr uint64_t mask = UINT64_C(0x0f0f0f0f0f0f0f0f);
    uint64_t x[2], y[2], lo[2], hi[2];
    std::memcpy(x, a, 16);
    std::memcpy(y, b, 16);
    for (int i = 0; i < 2; ++i) {
        lo[i] = (x[i] & mask) | ((y[i] & mask) << 4);
        hi[i] = ((x[i] & ~mask) >> 4) | (y[i] & ~mask);
    }
    std::memcpy(low, lo, 16);
    std::memcpy(high, hi, 16);
}
inline void encode4(const uint8_t* x, uint8_t* y) {
    zip(x + 1, x + 35, y, y + 16);
    zip(x + 18, x + 52, y + 32, y + 48);
}
inline void decode4(const uint8_t* x, uint8_t* y, const uint8_t* sc) {
    y[0] = 116 + (sc[0] & 15);
    y[17] = 116 + (sc[0] >> 4);
    y[34] = 116 + (sc[1] & 15);
    y[51] = 116 + (sc[1] >> 4);
    zip(x, x + 16, y + 1, y + 35);
    zip(x + 32, x + 48, y + 18, y + 52);
}
} // namespace host
} // namespace fastmx

#include "host_dense.hpp"

namespace fastmx {

inline size_t host_size(const uint8_t* b) { return host::get32(b + 4); }

// Call with the untrusted offset span before serving any rows. The caller
// separately authenticates the payload. This checks bounds and layout.
inline bool host_valid(const uint8_t* b, size_t span) {
    using namespace host;
    if (!b || span < 8) return false;
    bool dense = get32(b) == dense_magic;
    if (!dense && get32(b) != magic) return false;
    int dir = dense ? dense_starts : starts;
    uint32_t first = dense ? dense_patches : patches;
    auto size = host_size(b);
    if (size > span || size < first || size > aligned(dense_patches + 18 * total + groups + 1) ||
        offset(b, 0, dir) != first) return false;
    for (int g = 0; g < groups; ++g) {
        uint32_t end = offset(b, g + 1, dir), begin = offset(b, g, dir);
        if (end < begin || end > size || (end & 1)) return false;
        int n = group_start(g + 1) - group_start(g), prev = -1;
        for (auto k = begin; k < end; k += 2) {
            auto p = get16(b + k);
            int i = p >> 4, e = p & 15;
            if (i <= prev || i >= n || e == 4 || e == 5) return false;
            if (dense && tagged(b, group_start(g) + i)) return false;
            prev = i;
        }
    }
    if (dense) return dense_valid(b, size);
    return aligned(offset(b, groups)) == size;
}

inline std::vector<uint8_t> host_pack(const uint8_t* native, size_t nbytes = host::native_bytes) {
    using namespace host;
    if (!native || nbytes != native_bytes) throw std::invalid_argument("expected one 1214 MXFP4 expert");
    std::vector<uint8_t> b;
    b.reserve(patches + 32768);
    b.resize(patches);
    put32(b.data(), magic);
    for (int g = 0; g < groups; ++g) {
        put32(b.data() + starts + 4 * g, uint32_t(b.size()));
        int first = group_start(g), end = group_start(g + 1);
        for (int i = first; i < end; i += 8) {
            unsigned mask = 0;
            for (int j = 0; j < 8; ++j) {
                unsigned e = native[17 * (i + j)];
                if (e < 116 || e > 131) throw std::invalid_argument("unexpected 1214 MXFP4 exponent");
                if (e != 120 && e != 121) {
                    unsigned patch = ((i + j - first) << 4) | (e - 116);
                    b.push_back(uint8_t(patch));
                    b.push_back(uint8_t(patch >> 8));
                }
                mask |= (e & 1) << j;
            }
            b[flags + i / 8] = uint8_t(mask);
            encode4(native + 17 * i, b.data() + codes + 16 * i);
            encode4(native + 17 * (i + 4), b.data() + codes + 16 * (i + 4));
        }
    }
    put32(b.data() + starts + 4 * groups, uint32_t(b.size()));
    b.resize(aligned(uint32_t(b.size())));
    put32(b.data() + 4, uint32_t(b.size()));
    return b;
}

// Both pointers refer to whole experts. Adjacent disjoint four-block
// intervals may be restored concurrently into the same prefill allocation.
inline void host_unpack_rows(const uint8_t* b, uint8_t* native, int first_block, int nblocks) {
    using namespace host;
    if (first_block < 0 || first_block > total || nblocks < 0 || nblocks > total - first_block ||
        (first_block | nblocks) % 4) throw std::invalid_argument("invalid MXFP4 block interval");
    alignas(64) uint8_t sc[gu_group / 2];
    int end = first_block + nblocks;
    for (int i = first_block; i < end;) {
        int g = group_for(i), base = group_start(g);
        int until = std::min(end, group_start(g + 1));
        if (get32(b) == dense_magic) {
            scales<dense_flags>(b, g, sc);
            decode_tile(b, g, [&](int j, const uint8_t* data) {
                if (base + j < i || base + j >= until) return;
                auto* p = native + 17 * (base + j);
                *p = 116 + ((sc[j / 2] >> ((j & 1) * 4)) & 15);
                std::memcpy(p + 1, data, 16);
            });
        } else {
            scales(b, g, sc);
            for (int j = i; j < until; j += 4)
                decode4(b + codes + 16 * j, native + 17 * j, sc + (j - base) / 2);
        }
        i = until;
    }
}
inline void host_unpack(const uint8_t* b, uint8_t* native) {
    host_unpack_rows(b, native, 0, host::total);
}
} // namespace fastmx
