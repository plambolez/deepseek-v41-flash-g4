#pragma once
#include <cstdint>
#include <stdexcept>

namespace fastmx {
constexpr unsigned blocks = 3 * 368640, bytes = blocks * 17;
constexpr unsigned gpu_magic = 0x31584d46;
// Whole groups must divide each expert and fill all CUDA thread blocks.
// Power-of-two sizes can waste an entire wave on the 188-SM target.
constexpr bool valid_length(unsigned n) {
    return n >= 256 && n <= 2048 && n % 128 == 0 && blocks % (n * 4) == 0;
}
struct Header {
    unsigned magic, length, offsets, flags, raw, patch, nfix, end;
};
struct Tables {
    unsigned magic, length, bits, width;
    // Inverse of each 3-bit magnitude permutation as two four-byte words.
    unsigned lut[3][2];
    unsigned decode[3][4096];
};
static_assert(sizeof(unsigned) == 4 && sizeof(Header) == 32);

// The row format has a distinct length tag. A warp reads one 160-block
// gate/up row or two 72-block down rows. Old uniform lengths exclude 160.
namespace row {
constexpr unsigned gu = 160, down = 144;
constexpr unsigned gu_groups = 2 * blocks / 3 / gu;
constexpr unsigned groups = gu_groups + blocks / 3 / down;
constexpr unsigned flags = (sizeof(Header) + (groups + 1) * 4 + 15) & ~15u;
constexpr unsigned directory = flags + blocks / 4;
constexpr unsigned tiles = gu_groups / 16 + (groups - gu_groups) / 8;
constexpr unsigned patches = directory + (tiles + 1) * 4;
constexpr unsigned seed = 65536;
constexpr unsigned state_bytes = 80; // low 16 bits and 4-bit high lengths for 32 lanes
constexpr unsigned min_group = 144;  // room to read a word pair at any high-bit offset
} // namespace row

inline bool valid_tables(const Tables& t) {
    if (t.magic != gpu_magic) return false;
    if (t.length == row::gu) return t.bits == 10 && t.width == 2;
    return valid_length(t.length) && (t.width == 2 || t.width == 4) && t.bits >= 9 && t.bits <= 12;
}

inline bool matches(const Header& h, const Tables& t) {
    return h.length == t.length && (h.length == row::gu ? t.width == 2 && t.bits == 10 :
                                   (h.patch != h.raw) == (t.width == 4));
}

inline void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid FastMX GPU data");
}

inline unsigned context(const uint8_t* b) {
    if (*b == 121) return 1;
    if (*b != 120) return 0;
    for (int j = 1; j <= 16; ++j)
        if ((b[j] & 5) == 1 || (b[j] & 80) == 16) return 0;
    return 2;
}

inline unsigned canonical(unsigned x) {
    return ((x & 15) == 8 ? 0 : x & 15) | ((x & 240) == 128 ? 0 : x & 240);
}

} // namespace fastmx
