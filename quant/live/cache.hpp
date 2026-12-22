#pragma once
#include "../vector_ans.hpp"
#include <cstring>
#include <memory>
#include <span>

namespace trial {
using namespace mx;
constexpr int num = layers * experts;
constexpr uint64_t blob = 3 * matrix_bytes;
constexpr int groups(int role) { return (role == 2 ? N : F) / Scales::rows; }
constexpr int size_per(int role) { return blocks / groups(role); }

// A compact byte image per matrix. Accept only images built and verified
// here or the checksummed, private shards from this same experiment.
struct Encoded {
    std::vector<uint8_t> bytes;
    const uint8_t* bits;
    const uint32_t* starts;
    const uint16_t* patch;
    const uint8_t* flags;
    const VectorStream::States* states;
    const uint16_t* words;
    size_t size;
    int length;
    bool padded = false;

    void attach(int role) {
        static_assert(sizeof(VectorStream::States) == 132);
        length = size_per(role);
        size_t g = groups(role);
        size_t index = 4 * (g + 1), state_bytes = sizeof(VectorStream::States) * g;
        size_t fixed = index + state_bytes + 2 * (blocks / 8);
        if (bytes.size() < fixed || bytes.size() % 256) std::abort();
        starts = reinterpret_cast<const uint32_t*>(bytes.data());
        states = reinterpret_cast<const VectorStream::States*>(bytes.data() + index);
        bits = bytes.data() + index + state_bytes;
        flags = bits + blocks / 8;
        patch = reinterpret_cast<const uint16_t*>(bytes.data() + fixed);
        size_t patches = starts[g];
        if (patches > blocks || fixed + 2 * patches >= bytes.size() || starts[0]) std::abort();
        words = patch + patches;
        size = (bytes.size() - fixed) / 2 - patches;
        padded = true;
        size_t previous = size;
        for (size_t j = 0; j < g; ++j) {
            if (starts[j] > starts[j + 1] || starts[j + 1] > patches || states[j].offset >= previous) std::abort();
            previous = states[j].offset;
        }
        if (previous != 0) std::abort();
        for (size_t k = 0; k < patches; ++k)
            if ((patch[k] >> 4) >= length) std::abort();
    }

    void build(const uint8_t* p, int role, const Model& model) {
        length = size_per(role);
        Scales scales(p, role == 2 ? F : N);
        VectorStream stream(length);
        size_t used = stream.encode(p, model, length) + scales.bytes();
        bytes.resize(used);
        size_t at = 0;
        auto put = [&](const auto& a, auto& redirect) {
            redirect = reinterpret_cast<decltype(a.data())>(bytes.data() + at);
            if (!a.empty()) std::memcpy(bytes.data() + at, a.data(), a.size() * sizeof(a[0]));
            at += a.size() * sizeof(a[0]);
        };
        put(scales.starts, starts);
        put(stream.group, states);
        put(scales.bits, bits);
        put(stream.flags, flags);
        put(scales.patch, patch);
        put(stream.buf, words);
        size = stream.buf.size();
        if (at != used) std::abort();
    }

    void restore(int j, uint8_t* out) const {
        for (int i = 0; i < length; i += 8) {
            unsigned word = bits[(j * length + i) / 8];
            for (int k = 0; k < 8; ++k) out[i + k] = 120 + ((word >> k) & 1);
        }
        for (auto k = starts[j]; k < starts[j + 1]; ++k) out[patch[k] >> 4] = 116 + (patch[k] & 15);
    }
    void decode(uint8_t* dst, const Model& model, int j) const {
        uint8_t s[Scales::rows * N / 32];
        restore(j, s);
        const auto& g = states[j];
        const uint16_t* p = words + g.offset;
        auto lo = _mm512_loadu_si512(g.x), hi = _mm512_loadu_si512(g.x + 16);
        for (int k = 0; k < length; ++k, dst += 17) {
            dst[0] = s[k];
            const auto& t = model.table(s[k], flags[(j * length + k) / 8] & (1u << (k % 8)));
            auto a = VectorStream::get(lo, t, p);
            auto b = VectorStream::get(hi, t, p);
            _mm_storeu_si128((__m128i*)(dst + 1), _mm_or_si128(a, _mm_slli_epi16(b, 4)));
        }
        auto end = _mm512_set1_epi32(65536);
        const auto* limit = words + (j ? states[j - 1].offset : size);
        if (p > limit || (limit - p) >= (padded && !j ? 128 : 1) || _mm512_cmpneq_epi32_mask(lo, end) ||
            _mm512_cmpneq_epi32_mask(hi, end))
            std::abort();
    }
    void verify(const uint8_t* src, const Model& m, int role) const {
        uint8_t dst[17 * Scales::rows * N / 32];
        for (int j = 0; j < groups(role); ++j) {
            decode(dst, m, j);
            for (int k = 0; k < 17 * length; k += 17, src += 17) {
                if (dst[k] != src[0]) std::abort();
                for (int b = 1; b <= 16; ++b) {
                    int x = src[b], y = dst[k + b];
                    if (x == y) continue;
                    if (m.label != "ctx_zero" || values[x >> 4] != values[y >> 4] ||
                        values[x & 15] != values[y & 15])
                        std::abort();
                }
            }
        }
    }
};

inline Model read_model(const char* path, bool zero) {
    std::ifstream in(path);
    Model exact(in);
    Model canonical(in);
    if (exact.label != "ctx_exact" || canonical.label != "ctx_zero") std::abort();
    return zero ? canonical : exact;
}
} // namespace trial
