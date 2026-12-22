// Offline size probe for a possible warp decoder. One output byte per rANS
// transition, two consecutive native blocks per warp step. CPU correctness
// only. All restart costs are included. Does not measure any GPU timings.
#include "ans.hpp"
#include <algorithm>
#include <cstring>
#include <queue>

using namespace mx;
namespace {
constexpr int samples = 12, roles = 3;
constexpr int symbols = 256, lanes = 32;
struct Input {
    std::array<int, 3> ids;
    std::array<float, N> x;
    std::array<uint8_t, roles * matrix_bytes> w;
};
static_assert(sizeof(Input) == 18'821'132);
struct Table8 {
    unsigned freq[symbols]{}, start[symbols]{};
    unsigned decode[4096]{};
    // Maximize empirical log likelihood over 4096 slots. Each extra slot
    // has diminishing gain. Reserve support even for unseen legal symbols.
    void train(const uint64_t* counts, int context, bool zero) {
        auto legal = [=](int x) {
            if (context == 3) return true;
            if (zero && x == 8) return false;
            return context != 2 || (x & 5) != 1;
        };
        auto marginal = [&](int x) { return counts[x] * std::log1p(1. / freq[x]); };
        std::priority_queue<std::pair<double, int>> scores;
        int n = 0;
        for (int x = 0; x < symbols; ++x)
            if (legal(x & 15) && legal(x >> 4)) {
                freq[x] = 1;
                ++n;
                scores.emplace(marginal(x), x);
            }
        while (n++ < 4096) {
            int x = scores.top().second;
            scores.pop();
            ++freq[x];
            scores.emplace(marginal(x), x);
        }
        unsigned j = 0;
        for (unsigned x = 0; x < symbols; ++x) {
            start[x] = j;
            for (unsigned k = 0; k < freq[x]; ++k) decode[j++] = (x << 24) | (freq[x] << 12) | k;
        }
        if (j != 4096) std::abort();
    }

    void put(unsigned& state, uint16_t*& p, unsigned x) const {
        unsigned f = freq[x];
        if (!f) std::abort();
        if (state >= f << 20) {
            *--p = uint16_t(state);
            state >>= 16;
        }
        state = ((state / f) << 12) + state % f + start[x];
    }
    unsigned get(unsigned& state, const uint16_t*& p) const {
        unsigned code = decode[state & 4095];
        state = (state >> 12) * ((code >> 12) & 4095) + (code & 4095);
        if (state < 65536) state = (state << 16) | *p++;
        return code >> 24;
    }
};
int context(const uint8_t* b) {
    if (*b == 120) return Model::simple(b) ? 2 : 0;
    return *b == 121 ? 1 : 3;
}
unsigned code(uint8_t x, int ctx, bool zero) {
    if (!zero || ctx == 3) return x;
    return ((x & 15) == 8 ? 0 : x & 15) | ((x >> 4) == 8 ? 0 : x & 240);
}

struct Study {
    bool zero;
    Table8 tables[4];
    Study(const Input* data, bool merge) : zero(merge) {
        uint64_t counts[4][symbols]{};
        // Every third expert trains the byte model. Test on the other eight.
        for (int i = 0; i < samples; i += 3) {
            auto* p = data[i].w.data();
            for (int b = 0; b < roles * blocks; ++b, p += 17) {
                int ctx = context(p);
                for (int k = 1; k <= 16; ++k) ++counts[ctx][code(p[k], ctx, zero)];
            }
        }
        for (int j = 0; j < 4; ++j) tables[j].train(counts[j], j, zero);
    }

    uint64_t measure(const uint8_t* src, int length) const {
        if (length % 8 || blocks % length || length > 4096) std::abort();
        std::vector<uint16_t> scratch(16 * length);
        std::vector<uint8_t> flags(length), exps(length);
        std::vector<uint16_t> patches;
        uint64_t total = 4; // terminal patch offset
        for (int begin = 0; begin < blocks; begin += length) {
            auto* block = src + begin * 17;
            patches.clear();
            uint16_t* end = scratch.data() + scratch.size();
            auto* tail = end;
            unsigned states[lanes];
            std::fill_n(states, lanes, 65536u);
            for (int b = length - 1; b >= 0; --b) {
                auto* p = block + b * 17;
                int ctx = context(p);
                flags[b] = ctx == 2;
                exps[b] = 120 + (*p & 1);
                if (ctx == 3) {
                    if (*p < 116 || *p > 131) std::abort();
                    patches.push_back((b << 4) | (*p - 116));
                }
                for (int j = 15; j >= 0; --j)
                    tables[ctx].put(states[16 * (b & 1) + j], tail, code(p[j + 1], ctx, zero));
            }
            // One exponent bit + one context bit per block, plus literal
            // patches. Include each warp's states and two 32-bit offsets.
            total += length / 4 + 2 * patches.size() + sizeof(states) + 8 + 2 * (end - tail);
            for (auto v : patches) exps[v >> 4] = 116 + (v & 15);
            const uint16_t* p = tail;
            for (int b = 0; b < length; ++b) {
                auto* ref = block + b * 17;
                if (*ref != exps[b]) std::abort();
                int ctx = flags[b] ? 2 : exps[b] == 120 ? 0 : exps[b] == 121 ? 1 : 3;
                for (int j = 0; j < 16; ++j) {
                    unsigned x = tables[ctx].get(states[16 * (b & 1) + j], p);
                    unsigned y = ref[j + 1];
                    if (x != y && (!zero || values[x & 15] != values[y & 15] || values[x >> 4] != values[y >> 4]))
                        std::abort();
                }
            }
            if (p != end) std::abort();
            for (auto state : states)
                if (state != 65536) std::abort();
        }
        return (total + 255) & ~255ULL;
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) throw std::runtime_error("pairs PRIVATE_REPLAY");
    auto data = std::make_unique<Input[]>(samples);
    std::ifstream in(argv[1], std::ios::binary);
    if (!in.read((char*)data.get(), sizeof(Input) * samples) || in.peek() != EOF) std::abort();
    for (bool merge : {false, true}) {
        Study model(data.get(), merge);
        for (int group : {0, 2048, 1024, 512, 256}) {
            unsigned long long bytes = 0;
            for (int i = 0; i < samples; ++i)
                if (i % 3) {
                    for (int j = 0; j < roles; ++j) {
                        int length = group ? group : Scales::rows * (j == 2 ? F : N) / 32;
                        bytes += model.measure(data[i].w.data() + j * matrix_bytes, length);
                    }
                }
            std::printf("{\"mode\":\"%s\",\"blocks_per_group\":%d,\"bytes\":%llu,"
                        "\"weights\":%d,\"bpw\":%.8f}\n",
                        merge ? "ctx_zero" : "ctx_exact", group, bytes, 8 * roles * weights,
                        double(bytes) / (roles * weights));
            std::fflush(stdout);
        }
    }
}
