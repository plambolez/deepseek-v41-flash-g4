#pragma once
// Row-aligned paired FMX1. One lane produces the eight consecutive bytes
// consumed by one native half-block dot. A group never crosses a warp.
#include "format.hpp"
#include "host.hpp"
#include <bit>
#include <vector>

namespace fastmx::row {
static_assert(tiles == host::groups && gu == host::gu_group / 16 && down == host::down_group / 8);

inline unsigned first(unsigned g) {
    return g < gu_groups ? g * gu : 2 * host::matrix + (g - gu_groups) * down;
}

inline unsigned align(unsigned n, unsigned multiple) { return (n + multiple - 1) & ~(multiple - 1); }

// States are in [2^16,2^32). Keep their low words, the 32 lengths of
// the high words minus the leading one, then the remaining high bits.
// The refill stream starts on the next 16-bit boundary.
inline unsigned write_states(uint8_t* dst, const unsigned* state) {
    unsigned cursor = 0;
    for (unsigned l = 0; l < 32; ++l) {
        const unsigned s = state[l];
        require(s >= seed);
        const unsigned n = std::bit_width(s) - 17;
        dst[2*l] = uint8_t(s);
        dst[2*l + 1] = uint8_t(s >> 8);
        dst[64 + l/2] |= n << (4 * (l & 1));
        auto* p = dst + state_bytes + cursor / 8;
        const unsigned high = (s >> 16) & ((1u << n) - 1);
        host::put32(p, host::get32(p) | (high << (cursor & 7)));
        cursor += n;
    }
    return state_bytes + (cursor + 15) / 16 * 2;
}

inline std::vector<uint8_t> pack(const uint8_t* native, const unsigned freq[][256],
                                 const unsigned start[][256], bool merge) {
    Header h{gpu_magic, gu, sizeof(Header), flags, directory, patches, 0, 0};
    std::vector<uint8_t> out;
    out.reserve(bytes);
    out.resize(patches);
    for (unsigned tile = 0; tile < tiles; ++tile) {
        host::put32(out.data() + directory + 4 * tile, unsigned(out.size()));
        const unsigned begin = host::group_start(tile), end = host::group_start(tile + 1);
        for (unsigned b = begin; b < end; ++b) {
            const auto* p = native + 17 * b;
            out[flags + b / 4] |= context(p) << (2 * (b & 3));
            if (*p == 120 || *p == 121) continue;
            require(*p >= 116 && *p <= 131);
            const unsigned v = ((b - begin) << 4) + *p - 116;
            out.push_back(uint8_t(v));
            out.push_back(uint8_t(v >> 8));
            ++h.nfix;
        }
    }
    host::put32(out.data() + directory + 4 * tiles, unsigned(out.size()));
    out.resize(align(out.size(), 4));

    uint16_t sink[gu * 16];
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned begin = first(g), end = first(g+1);
        const unsigned at = out.size();
        host::put32(out.data() + h.offsets + 4 * g, at);
        unsigned states[32];
        auto* tail = sink + gu * 16;
        // Two final symbol bytes fit in the unused low word of the
        // terminating state. They need no table transitions or refills.
        for (unsigned pos = end; pos > begin;) {
            pos -= 16;
            const auto ctx = host::get32(out.data() + flags + pos / 4);
            const auto* p = native + 17 * pos + 1;
            const bool last = pos == end - 16;
            if (last) {
                for (int l = 0; l < 32; ++l) {
                    const auto* q = p + 17 * (l / 2) + 8 * (l & 1);
                    const unsigned raw = merge ? canonical(q[6]) | (canonical(q[7]) << 8) : host::get16(q + 6);
                    states[l] = seed | raw;
                }
            }
            for (int j = last ? 5 : 7; j >= 0; --j) {
                for (int l = 31; l >= 0; --l) {
                    const unsigned c = (ctx >> (l & 30)) & 3;
                    const unsigned code = p[17 * (l / 2) + 8 * (l & 1) + j];
                    const unsigned sym = merge ? canonical(code) : code;
                    const unsigned f = freq[c][sym];
                    require(f);
                    unsigned& s = states[l];
                    if (s >= (f << 22)) {
                        *--tail = uint16_t(s);
                        s >>= 16;
                    }
                    s = ((s / f) << 10) + s % f + start[c][sym];
                }
            }
        }
        out.resize(at + min_group);
        const unsigned data = at + write_states(out.data() + at, states);
        const unsigned len = 2 * (sink + gu * 16 - tail);
        // No vector load may straddle the two independently uploaded projections.
        const unsigned alignment = (g + 1 == gu_groups || g + 1 == groups) ? 16 : 4;
        out.resize(align(std::max(at + min_group, data + len), alignment));
        std::memcpy(out.data() + data, tail, len);
    }
    h.end = out.size();
    host::put32(out.data() + h.offsets + 4 * groups, h.end);
    std::memcpy(out.data(), &h, sizeof(h));
    return out;
}

// Checked before indexing any directory or passing a packet to CUDA.
// As in the original FMX1 format, payload integrity is verified offline.
inline bool valid(const uint8_t* p, size_t span, const Header& h) {
    if (h.magic != gpu_magic || h.length != gu || h.offsets != sizeof(Header) ||
        h.flags != flags || h.raw != directory || h.patch != patches || h.nfix > blocks ||
        h.end < patches + h.nfix * 2 || h.end > span || span - h.end >= 256 || h.end % 16)
        return false;
    unsigned prev = patches;
    if (host::get32(p + directory) != prev) return false;
    for (unsigned t = 0; t < tiles; ++t) {
        const unsigned next = host::get32(p + directory + 4 * (t + 1));
        if (next < prev || next > patches + h.nfix * 2 || next % 2) return false;
        const unsigned count = t < 2 * host::gu_groups ? host::gu_group : host::down_group;
        unsigned lower = 0;
        for (unsigned j = prev; j < next; j += 2) {
            const unsigned v = host::get16(p + j), idx = v >> 4;
            if (idx >= count || idx < lower || (v & 15) == 4 || (v & 15) == 5) return false;
            lower = idx + 1;
        }
        prev = next;
    }
    if (prev != patches + h.nfix * 2) return false;
    prev = align(prev, 4);
    if (host::get32(p + h.offsets) != prev) return false;
    for (unsigned g = 1; g <= groups; ++g) {
        const unsigned end = host::get32(p + h.offsets + 4 * g);
        if (end < prev + min_group || end > h.end || end % 4 || (g == gu_groups && end % 16)) return false;
        prev = end;
    }
    return prev == h.end;
}

inline void verify(const uint8_t* p, const Header& h, const Tables& t, const uint8_t* native, bool merge) {
    unsigned patch = patches;
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned begin = first(g), end = first(g + 1);
        const unsigned at = host::get32(p + h.offsets + 4 * g);
        const unsigned stop = host::get32(p + h.offsets + 4 * (g + 1));
        unsigned s[32], cursor = 0;
        for (unsigned l = 0; l < 32; ++l) {
            const unsigned n = (p[at + 64 + l / 2] >> (4 * (l & 1))) & 15;
            const unsigned bits = host::get32(p + at + state_bytes + cursor / 8) >> (cursor & 7);
            const unsigned hi = (1u << n) | (bits & ((1u << n) - 1));
            s[l] = (hi << 16) | host::get16(p + at + 2 * l);
            cursor += n;
        }
        unsigned pos = at + state_bytes + (cursor + 15) / 16 * 2;
        for (unsigned b = begin; b < end; b += 16) {
            const unsigned ctx = host::get32(p + flags + b / 4);
            const int tile = host::group_for(b);
            const unsigned until = host::get32(p + directory + 4 * (tile + 1));
            for (unsigned i = b; i < b + 16; ++i) {
                unsigned c = (ctx >> (2 * (i - b))) & 3;
                require(c < 3);
                unsigned e = 120 + (c == 1);
                if (patch < until) {
                    const unsigned v = host::get16(p + patch);
                    if (host::group_start(tile) + (v >> 4) == i) {
                        require(c == 0);
                        e = 116 + (v & 15);
                        patch += 2;
                    }
                }
                require(e == native[17*i]);
            }
            for (int j = 0; j < 8; ++j) {
                for (unsigned l = 0; l < 32; ++l) {
                    unsigned val;
                    if (b + 16 == end && j >= 6) {
                        require((s[l] >> 16) == 1);
                        val = (s[l] >> (8 * (j - 6))) & 255;
                    } else {
                        const unsigned c = (ctx >> (l & 30)) & 3;
                        const unsigned info = t.decode[c][s[l] & 1023];
                        s[l] = (s[l] >> 10) * ((info >> 12) & 4095) + (info & 4095);
                        if (s[l] < seed) {
                            require(pos + 2 <= stop);
                            s[l] = (s[l] << 16) | host::get16(p + pos);
                            pos += 2;
                        }
                        val = info >> 24;
                    }
                    const unsigned ref = native[17 * (b + l/2) + 1 + 8 * (l & 1) + j];
                    require(val == (merge ? canonical(ref) : ref));
                }
            }
        }
        const unsigned alignment = (g + 1 == gu_groups || g + 1 == groups) ? 16 : 4;
        require(align(std::max(at + min_group, pos), alignment) == stop);
    }
    require(patch == patches + h.nfix * 2);
}
} // namespace fastmx::row
