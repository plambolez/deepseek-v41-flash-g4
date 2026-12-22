#pragma once
// Static four-state rANS with 12-bit frequencies and 16-bit refills.
// Each 16-row group has its own states and can be decoded independently.
#include "scales.hpp"
#include <fstream>
#include <chrono>
#include <memory>
#include <numeric>
namespace mx {

struct Table {
    uint32_t map[16], freq[16], start[16], decode[4096];
    void init(std::istream* in) {
        for (int j = 0; j < 16; ++j) {
            if (in)
                *in >> map[j];
            else
                map[j] = j;
        }
        unsigned sum = 0;
        for (int j = 0; j < 16; ++j) {
            if (in)
                *in >> freq[j];
            else
                freq[j] = 256;
            if ((in && !*in) || map[j] > 15 || freq[j] >= 4096 || sum + freq[j] > 4096) std::abort();
            start[j] = sum;
            for (unsigned k = 0; k < freq[j]; ++k) decode[sum++] = (j << 24) | (freq[j] << 12) | k;
        }
        if (sum != 4096) std::abort();
        for (auto v : map)
            if (!freq[v]) std::abort();
    }
    inline void put(uint32_t& x, uint16_t*& p, unsigned code) const {
        unsigned symbol = map[code], f = freq[symbol];
        if (x >= (f << 20)) {
            *--p = uint16_t(x);
            x >>= 16;
        }
        x = ((x / f) << 12) + (x % f) + start[symbol];
    }
    inline unsigned get(uint32_t& x, const uint16_t*& p) const {
        uint32_t info = decode[x & 4095];
        x = (x >> 12) * ((info >> 12) & 4095) + (info & 4095);
        if (x < 65536) x = (x << 16) | *p++;
        return info >> 24;
    }
};

struct Model {
    std::string label;
    Table tables[4];
    bool context;
    explicit Model(std::istream& in) {
        in >> label;
        tables[0].init(&in);
        tables[1].init(&in);
        context = label.starts_with("ctx_");
        if (context) tables[3].init(&in);
        tables[2].init(nullptr);
    }
    static bool simple(const uint8_t* src) {
        if (*src != 120) return false;
        for (int j = 1; j <= 16; ++j)
            if ((src[j] & 5) == 1 || (src[j] & 80) == 16) return false;
        return true;
    }
    const Table& table(unsigned scale, bool simple = false) const {
        if (simple) return tables[3];
        return tables[scale - 120u < 2u ? scale - 120u : 2u];
    }
};

// The scratch stream grows backwards. The 16-bit payload is followed
// logically by four stored starting states (16 bytes charged per group).
struct Group {
    uint32_t state[4];
    unsigned offset;
};
struct Stream {
    std::vector<uint16_t> buf;
    std::vector<Group> group;
    std::vector<uint8_t> flags;
    explicit Stream(int length) : buf(weights + 4), group(blocks / length) {}
    size_t encode(const uint8_t* src, const Model& model, int length) {
        if (model.context) flags.assign(blocks / 8, 0);
        auto* end = buf.data() + weights;
        auto* p = end;
        for (int first = 0; first < blocks; first += length) {
            auto& g = group[first / length];
            auto& x = g.state;
            std::fill_n(x, 4, 65536u);
            for (int i = first + length - 1; i >= first; --i) {
                const auto* b = src + 17 * i;
                bool simple = model.context && Model::simple(b);
                if (simple) flags[i / 8] |= 1u << (i % 8);
                const Table& t = model.table(*b, simple);
                for (int j = 16; j >= 2; j -= 2) {
                    t.put(x[3], p, b[j] >> 4);
                    t.put(x[2], p, b[j] & 15);
                    t.put(x[1], p, b[j - 1] >> 4);
                    t.put(x[0], p, b[j - 1] & 15);
                }
            }
            g.offset = p - buf.data();
        }
        return 2 * (end - p) + group.size() * sizeof(Group) + flags.size();
    }
    void decode(uint8_t* dst, const Scales& scales, const Model& model, int length, size_t first = 0,
                size_t last = SIZE_MAX) const {
        uint8_t exps[Scales::rows * N / 32];
        for (size_t j = first; j < std::min(group.size(), last); ++j) {
            const auto& g = group[j];
            const uint16_t* p = buf.data() + g.offset;
            uint32_t x[4];
            std::copy_n(g.state, 4, x);
            scales.restore(j, exps);
            for (int i = 0; i < length; ++i, dst += 17) {
                dst[0] = exps[i];
                bool simple = model.context && (flags[(j * length + i) / 8] & (1u << (i % 8)));
                const Table& t = model.table(*dst, simple);
                for (int k = 1; k <= 16; k += 2) {
                    unsigned a = t.get(x[0], p), b = t.get(x[1], p);
                    unsigned c = t.get(x[2], p), d = t.get(x[3], p);
                    dst[k] = a | (b << 4);
                    dst[k + 1] = c | (d << 4);
                }
            }
            if (p != buf.data() + (j ? group[j - 1].offset : weights)) std::abort();
            for (auto v : x)
                if (v != 65536) std::abort();
        }
    }
};

} // namespace mx
