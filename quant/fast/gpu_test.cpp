// Portable byte-level test, no CUDA device or model download.
#include "../../basalt/src/fmx/gpu.hpp"
#include "../../basalt/src/fmx/fused.hpp"
#include "../../basalt/src/fmx/residency.hpp"
#include "zero_signs.hpp"
#include <iostream>
#include <random>
using namespace fastmx;

// Six shared experts exercise both split groups and split launches.
static void test_plans(int rows) {
    uint8_t weights[6]{};
    const uint8_t* src[6];
    int order[6], start[7], token[96], row[96];
    bool seen[96]{};
    for (int i = 0; i < 6; ++i) {
        start[i] = rows * i;
        order[i] = 5 - i;
        src[i] = weights + order[i];
        for (int j = 0; j < rows; ++j) {
            token[start[i] + j] = j;
            row[start[i] + j] = 6 * j + i;
        }
    }
    start[6] = 6 * rows;
    int launches = 0;
    paired_plans(src, order, 6, start, token, row, [&](const Groups& plan, int ng, int ne) {
        require(ng > 0 && ng <= ne && ne <= 36);
        ++launches;
        int offset = 0;
        for (int i = 0; i < ng; ++i) {
            const auto& g = plan.expert[i];
            require(g.first == offset && g.count >= 1 && g.count <= max_columns);
            offset += g.count;
            for (int j = 0; j < g.count; ++j) {
                int dst = g.dst[j];
                require(dst < 6 * rows && !seen[dst] && g.token[j] == dst / 6 && g.paired == weights + dst % 6);
                seen[dst] = true;
            }
        }
        require(offset == ne);
    });
    require(rows <= 6 ? launches == 1 : launches > 1);
    for (int j = 0; j < 6 * rows; ++j) require(seen[j]);
}

static void test_residency() {
    // All eight compact seats in each layer, one permanently oversized
    // packet of each kind, and enough room for both exchange spares.
    using Layout = CompactLayout<2, 24>;
    std::array<uint8_t, 48> kind{};
    int rank[48]{};
    bool active[24]{};
    double score[48]{};
    for (int i = 0; i < 48; ++i) {
        rank[i] = 24 - (i % 24);
        kind[i] = i % 24 < 12;
    }
    const size_t stride = 16406528;
    auto size = [&](int id) {
        if (kind[id]) return stride + (id % 24 == 0 ? 256 : 0);
        return Layout::stride + (id % 24 == 23 ? 256 : 0);
    };
    const size_t warm = 24 * Layout::stride + 4096;
    Layout window, plain;
    require(window.plan(kind, rank, size, warm, stride, false));
    require(plain.plan(kind, rank, size, warm, stride, true));
    require(window.host_bytes + window.moved * stride <= warm);
    require(window.host_bytes + (window.moved + 1) * stride > warm);
    require(plain.moved == 0 && plain.host_bytes == window.host_bytes);
    for (int l = 0; l < 2; ++l) {
        int begin = l * 24;
        require(!window.displaced[begin] && window.displaced[begin + 1]);
        require(!window.on_card[begin + 23] && window.on_card[begin + 22]);
        for (int i = 0; i < Layout::seats; ++i)
            require(window.owners[l * Layout::seats + i] == begin + 22 - i);
    }
    active[22] = true;
    score[36] = 1.99;
    require(window.victim(1, 36, active, score) == -1);
    score[36] = 2;
    require(window.victim(1, 36, active, score) == Layout::seats + 1);
    std::fill_n(active, 24, true);
    require(window.victim(1, 36, active, score) == -1);
    Layout small, dense;
    require(!small.plan(kind, rank, size, 1, stride, false));
    kind[19] = 2;
    require(!dense.plan(kind, rank, size, warm, stride, false));
}

int main() {
    test_residency();
    for (int rows : {1, 6, 7, 8, 16}) test_plans(rows);
    std::vector<uint8_t> v(bytes);
    std::mt19937 rng(1214);
    for (unsigned i = 0; i < blocks; ++i) {
        auto b = v.data() + 17 * i;
        b[0] = i % 1023 == 0 ? 116 : i % 256 == 255 ? 131 : i % 3 == 0 ? 121 : 120;
        for (int j = 1; j <= 16; ++j) {
            b[j] = rng() & 255;
            if (i % 3 == 2) b[j] &= 0xee;
        }
    }
    std::vector<uint8_t> canonical_bytes(bytes);
    auto signs = zero_signs::encode(v.data(), canonical_bytes.data());
    zero_signs::restore(canonical_bytes.data(), signs);
    require(canonical_bytes == v && !signs.empty());
    signs.pop_back();
    zero_signs::encode(v.data(), canonical_bytes.data());
    bool rejected = false;
    try {
        zero_signs::restore(canonical_bytes.data(), signs);
    } catch (const std::runtime_error&) { rejected = true; }
    require(rejected);
    for (auto [width, length, bits, merge] :
         {std::array<int, 4>{2, 1024, 10, 0}, {2, 1152, 10, 1}, {4, 512, 11, 0}, {2, 2048, 12, 0},
          {2, 160, 10, 0}, {2, 160, 10, 1}}) {
        Coder coder(width, length, bits, merge);
        coder.train(v.data());
        coder.finish();
        auto encoded = coder.pack(v.data());
        require(gpu_valid(encoded.data(), encoded.size()));
        require(!gpu_valid(encoded.data(), encoded.size() - 1));
        gpu_verify(encoded.data(), encoded.size(), coder.tables, v.data(), merge);
        Header h;
        std::memcpy(&h, encoded.data(), sizeof(h));
        require(h.nfix >= 2);
        if (length == row::gu) {
            const auto invalid = [&](unsigned offset, unsigned value) {
                unsigned saved = host::get32(encoded.data() + offset);
                host::put32(encoded.data() + offset, value);
                require(!gpu_valid(encoded.data(), encoded.size()));
                host::put32(encoded.data() + offset, saved);
            };
            invalid(h.raw + 4, h.patch + 1);
            invalid(h.raw + 8, h.end);
            invalid(h.offsets + 4, host::get32(encoded.data() + h.offsets) + 32);
            const auto matrix = h.offsets + 4 * row::gu_groups;
            invalid(matrix, host::get32(encoded.data() + matrix) + 4);
            invalid(h.offsets + 4 * row::groups, h.end - 16);
            std::memcpy(encoded.data() + h.patch + 2, encoded.data() + h.patch, 2);
        } else std::memcpy(encoded.data() + h.patch + 4, encoded.data() + h.patch, 4);
        require(!gpu_valid(encoded.data(), encoded.size()));
        require(!gpu_valid(encoded.data(), 0));
    }
    for (int x = 0; x < 256; ++x) {
        unsigned y = canonical(x);
        require(y == canonical(y));
        for (int shift : {0, 4}) {
            unsigned original = (x >> shift) & 15;
            require(((y >> shift) & 15) == (original == 8 ? 0u : original));
        }
    }
    std::cout << "Paired, row-aligned, four-weight, signed-zero and damaged-stream checks passed\n";
}
