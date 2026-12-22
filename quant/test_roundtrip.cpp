// Portable synthetic coverage for both matrix shapes, special exponents,
// explicit signed zeros, group seeks, odd/even symbols and raw escapes.
#include "ans.hpp"
#include "packed.hpp"
#include <cstring>

using namespace mx;

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::vector<uint8_t> src(matrix_bytes), dst(matrix_bytes);
    for (int i = 0; i < blocks; ++i) {
        auto* p = src.data() + 17 * i;
        p[0] = i % 7 ? 120 + (i & 1) : 116 + (i % 16);
        for (int j = 1; j <= 16; ++j) p[j] = uint8_t(i * 17 + j * 31);
        if (i % 4 == 0) std::memset(p + 1, 0x80, 16);
    }
    for (int n : {N, F}) {
        Scales scales(src.data(), n);
        int width = Scales::rows * n / 32;
        std::ifstream tables(argv[1]);
        for (const char* label : {"ctx_exact", "ctx_zero"}) {
            Model model(tables);
            if (model.label != label) return 2;
            Stream stream(width);
            stream.encode(src.data(), model, width);
            for (int j = blocks / width - 1; j >= 0; --j)
                stream.decode(dst.data() + j * width * 17, scales, model, width, j, j + 1);
            for (int j = 0; j < matrix_bytes; ++j) {
                unsigned a = src[j], b = dst[j];
                if (a == b) continue;
                if (j % 17 == 0 || model.label == "ctx_exact" || values[a & 15] != values[b & 15] ||
                    values[a >> 4] != values[b >> 4])
                    return 3;
            }
        }
        Dictionary d;
        for (auto& table : d.tab) {
            for (auto& book : table.books) book = {-96, -48, -24, -8, 0, 16, 40, 96};
            table.update();
        }
        std::vector<int8_t> out;
        std::vector<uint8_t> tags(blocks);
        for (int i = 0; i < blocks; ++i) {
            int s = src[17 * i];
            tags[i] = s == 120 || s == 121 ? ((s - 120) * 128 + i % 127) : 127;
        }
        Packed packed(src.data(), n, d, out, UINT32_MAX, tags.data());
        for (int g = 0; g < blocks / width; ++g) {
            uint32_t next = packed.starts[g];
            for (int k = g * width; k < (g + 1) * width; k += 2) {
                uint8_t exps[2];
                int8_t v[64];
                packed.decode_pair(k, next, d, v, exps);
                if (std::memcmp(v, out.data() + 32 * k, sizeof(v)) || exps[0] != src[k * 17] ||
                    exps[1] != src[k * 17 + 17])
                    return 4;
            }
            if (next != packed.starts[g + 1]) return 5;
        }
    }
    src[0] = 115;
    try {
        Scales invalid(src.data(), N);
        return 6;
    } catch (const std::runtime_error&) {
    }
    return 0;
}
