#pragma once
#include "format.hpp"
#include "row_codec.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <vector>

namespace fastmx {
struct Coder {
    bool merge_zeros;
    Tables tables{};
    uint8_t forward[3][8]{};
    uint64_t hist[3][256]{};
    unsigned freq[3][256]{}, start[3][256]{};

    Coder(int width, int length, int bits, bool merge = false) : merge_zeros(merge) {
        require(!merge || width == 2);
        tables.magic = gpu_magic;
        tables.width = width;
        tables.length = length;
        tables.bits = bits;
        require(valid_tables(tables));
        // Pair magnitudes with similar frequencies within each context.
        constexpr int perm[3][8] = {{0, 7, 1, 6, 2, 3, 4, 5}, {0, 3, 1, 2, 4, 5, 6, 7}, {0, 5, 2, 4, 6, 7, 1, 3}};
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < 8; ++i) {
                tables.lut[c][i / 4] |= unsigned(perm[c][i]) << (8 * (i % 4));
                forward[c][perm[c][i]] = i;
            }
    }

    // One byte of entropy-coded group IDs and one literal byte per four weights.
    unsigned split(const uint8_t* p, int c, unsigned& raw) const {
        if (tables.width == 2) return merge_zeros ? canonical(*p) : *p;
        unsigned symbol = 0;
        raw = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned x = p[i / 2] >> (4 * (i % 2));
            unsigned m = forward[c][x & 7];
            symbol |= (m >> 1) << (2 * i);
            raw |= ((m & 1) | ((x & 8) >> 2)) << (2 * i);
        }
        return symbol;
    }

    void train(const uint8_t* native) {
        for (unsigned i = 0; i < blocks; ++i, native += 17) {
            int c = context(native);
            unsigned raw = 0;
            for (unsigned j = 1; j <= 16; j += tables.width / 2)
                ++hist[c][split(native + j, c, raw)];
        }
    }

    void finish() {
        for (int c = 0; c < 3; ++c) {
            auto f = freq[c];
            auto gain = [&](unsigned x) { return hist[c][x] * std::log1p(1.0 / f[x]); };
            std::priority_queue<std::pair<double, unsigned>> heap;
            for (unsigned x = 0; x < 256; ++x) {
                bool illegal = false;
                if (c == 2) {
                    if (tables.width == 2)
                        illegal = (x & 5) == 1 || (x & 80) == 16;
                    else
                        for (int i = 0; i < 8; i += 2)
                            illegal |= ((x >> i) & 3) == 3;
                }
                if (merge_zeros && canonical(x) != x) illegal = true;
                if (!illegal) {
                    f[x] = 1;
                    heap.emplace(gain(x), x);
                }
            }
            for (unsigned k = heap.size(); k < (1u << tables.bits); ++k) {
                unsigned x = heap.top().second;
                heap.pop();
                ++f[x];
                heap.emplace(gain(x), x);
            }
            unsigned n = 0;
            for (unsigned x = 0; x < 256; ++x) {
                start[c][x] = n;
                for (unsigned j = 0; j < f[x]; ++j)
                    tables.decode[c][n++] = (x << 24) | (f[x] << 12) | j;
            }
        }
    }

    std::vector<uint8_t> pack(const uint8_t* native) const {
        if (tables.length == row::gu) return row::pack(native, freq, start, merge_zeros);
        const unsigned length = tables.length, bits = tables.bits, width = tables.width;
        const unsigned groups = blocks / length;
        Header h{gpu_magic, length, sizeof(Header), 0, 0, 0, 0, 0};
        h.flags = (h.offsets + 4 * (groups + 1) + 15) & ~15u;
        h.raw = h.flags + blocks / 4;
        h.patch = h.raw + (width == 4 ? blocks * 8 : 0);
        std::vector<uint8_t> out(h.patch);
        std::vector<uint32_t> patches;
        for (unsigned b = 0; b < blocks; ++b) {
            auto p = native + b * 17;
            out[h.flags + b / 4] |= context(p) << (2 * (b % 4));
            if (*p != 120 && *p != 121) patches.push_back((b << 8) | *p);
        }
        h.nfix = patches.size();
        out.resize((out.size() + 4 * patches.size() + 15) & ~size_t(15));
        if (h.nfix) std::memcpy(out.data() + h.patch, patches.data(), 4 * h.nfix);
        std::vector<uint16_t> sink(length * 16);
        auto offset = [&](unsigned g) {
            unsigned n = out.size();
            std::memcpy(out.data() + h.offsets + 4 * g, &n, 4);
        };
        for (unsigned g = 0; g < groups; ++g) {
            offset(g);
            unsigned states[32];
            std::fill_n(states, 32, 65536u);
            auto end = sink.data() + sink.size(), tail = end;
            for (int b = (g + 1) * length - 1; b >= int(g * length); --b) {
                unsigned c = (out[h.flags + b / 4] >> (2 * (b % 4))) & 3;
                for (int j = 32 / width - 1; j >= 0; --j) {
                    unsigned raw = 0, sym = split(native + 17 * b + 1 + j * (width / 2), c, raw);
                    if (width == 4) out[h.raw + 8 * b + j] = raw;
                    unsigned f = freq[c][sym];
                    require(f);
                    unsigned& s = states[(b % width) * (32 / width) + j];
                    if (s >= (f << (32 - bits))) {
                        *--tail = uint16_t(s);
                        s >>= 16;
                    }
                    s = ((s / f) << bits) + (s % f) + start[c][sym];
                }
            }
            unsigned at = out.size(), n = 2 * (end - tail);
            out.resize((at + 128 + n + 15) & ~15u);
            std::memcpy(out.data() + at, states, 128);
            std::memcpy(out.data() + at + 128, tail, n);
        }
        offset(groups);
        h.end = out.size();
        std::memcpy(out.data(), &h, sizeof(h));
        return out;
    }
};

inline bool gpu_valid(const uint8_t* src, size_t span) {
    if (span < sizeof(Header) || span > 3 * bytes) return false;
    Header h;
    std::memcpy(&h, src, sizeof(h));
    if (h.length == row::gu) return row::valid(src, span, h);
    if (h.magic != gpu_magic || !valid_length(h.length) || h.end > span || span - h.end >= 256 || h.nfix > blocks ||
        h.offsets != sizeof(Header) || h.flags != ((h.offsets + 4 * (blocks / h.length + 1) + 15) & ~15u) ||
        h.raw != h.flags + blocks / 4 || (h.patch != h.raw && h.patch != h.raw + 8 * blocks) ||
        h.end < h.patch + 4 * h.nfix)
        return false;
    unsigned prev = 0;
    for (unsigned i = 0; i <= blocks / h.length; ++i) {
        unsigned offset;
        std::memcpy(&offset, src + h.offsets + i * 4, 4);
        if (offset > h.end || offset % 16 || (i ? offset < prev + 128 : offset < h.patch + 4 * h.nfix)) return false;
        prev = offset;
    }
    unsigned previous = 0;
    for (unsigned i = 0; i < h.nfix; ++i) {
        unsigned patch;
        std::memcpy(&patch, src + h.patch + i * 4, 4);
        if ((patch >> 8) >= blocks || (i && (patch >> 8) <= previous)) return false;
        previous = patch >> 8;
    }
    return prev == h.end;
}

inline void gpu_verify(const uint8_t* src, size_t span, const Tables& t, const uint8_t* original, bool merge = false) {
    require(gpu_valid(src, span));
    Header h;
    std::memcpy(&h, src, sizeof(h));
    require(valid_tables(t) && matches(h, t));
    if (h.length == row::gu) return row::verify(src, h, t, original, merge);
    auto offsets = reinterpret_cast<const unsigned*>(src + h.offsets);
    unsigned patch = 0;
    for (unsigned g = 0; g < blocks / t.length; ++g) {
        unsigned states[32];
        std::memcpy(states, src + offsets[g], 128);
        unsigned pos = offsets[g] + 128;
        for (unsigned b = g * t.length; b < (g + 1) * t.length; ++b) {
            unsigned c = (src[h.flags + b / 4] >> (2 * (b % 4))) & 3;
            require(c < 3);
            unsigned e = c == 1 ? 121 : 120;
            if (patch < h.nfix) {
                unsigned v;
                std::memcpy(&v, src + h.patch + 4 * patch, 4);
                if (v >> 8 == b) {
                    e = v & 255;
                    ++patch;
                }
            }
            require(e == *original++);
            for (unsigned j = 0; j < 32 / t.width; ++j) {
                unsigned& s = states[(b % t.width) * (32 / t.width) + j];
                unsigned tag = t.decode[c][s & ((1u << t.bits) - 1)];
                s = (s >> t.bits) * ((tag >> 12) & 4095) + (tag & 4095);
                if (s < 65536) {
                    require(pos + 2 <= offsets[g + 1]);
                    s = s * 65536 + src[pos] + 256 * src[pos + 1];
                    pos += 2;
                }
                unsigned symbol = tag >> 24;
                if (t.width == 2) {
                    unsigned ref = *original++;
                    require(symbol == (merge ? canonical(ref) : ref));
                } else {
                    unsigned raw = src[h.raw + 8 * b + j];
                    for (int i = 0; i < 4; ++i) {
                        unsigned m = ((symbol & 3) * 2) + (raw & 1);
                        unsigned x = ((t.lut[c][m / 4] >> (8 * (m % 4))) & 7) + ((raw & 2) << 2);
                        require(x == ((*original >> (4 * (i % 2))) & 15));
                        original += i % 2;
                        raw >>= 2;
                        symbol >>= 2;
                    }
                }
            }
        }
        require(pos <= offsets[g + 1] && offsets[g + 1] - pos < 16);
        for (unsigned v : states)
            require(v == 65536);
    }
    require(patch == h.nfix);
}
} // namespace fastmx
