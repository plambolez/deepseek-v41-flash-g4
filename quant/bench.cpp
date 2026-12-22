// CPU row kernel comparison. Use the same Q8_0 input for every implementation.
// Each call produces raw linear rows, before any SwiGLU or expert summation.
#include "packed.hpp"
#include "vector_ans.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <random>
#include <memory>
#include <numeric>
using namespace mx;

struct Q8 {
    uint16_t scale;
    int8_t v[32];
};
static_assert(sizeof(Q8) == 34);
struct Input {
    Q8 q[N / 32];
    __m512i pair[N / 64];
    __m512 scales[N / 64];

    explicit Input(unsigned seed) {
        std::mt19937 rng(seed);
        for (auto& b : q) {
            b.scale = (9 + rng() % 3) << 10; // exact FP16 power of two
            for (auto& v : b.v) v = int(rng() % 255) - 127;
        }
        for (int p = 0; p < N / 64; ++p) {
            auto a = _mm256_loadu_si256((const __m256i*)q[2 * p].v);
            auto b = _mm256_loadu_si256((const __m256i*)q[2 * p + 1].v);
            pair[p] = _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
            scales[p] =
                _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(scale(2 * p)), _mm512_set1_ps(scale(2 * p + 1)));
        }
    }
    float scale(int j) const { return std::ldexp(1.f, (q[j].scale >> 10) - 15); }
};

struct Matrix {
    int width;
    const uint8_t* src;
    Scales exact;
    std::vector<int8_t> reference;
    Packed low;
    std::vector<uint8_t> codes, exponents;
    // The optional same-node comparison copies the reference matrix onto
    // this node, with one encoded stream for its numerical-lossless variant.
    std::vector<uint8_t> local;
    const Model* entropy;
    std::unique_ptr<Stream> stream;
    std::unique_ptr<VectorStream> vector_stream;

    Matrix(const uint8_t* p, int n, const Dictionary& d, unsigned threshold, const Model* model)
        : width(n / 32), src(p), exact(p, n), low(p, n, d, reference, threshold), codes(blocks * 16),
          exponents(blocks), entropy(model) {
        if (entropy) {
            local.assign(p, p + matrix_bytes);
            src = local.data();
            int len = Scales::rows * width;
            stream = std::make_unique<Stream>(len);
            stream->encode(p, *model, len);
            vector_stream = std::make_unique<VectorStream>(len);
            vector_stream->encode(p, *model, len);
        }
        for (int b = 0; b < blocks; ++b) exponents[b] = p[b * 17];
        for (int b = 0; b < blocks; b += 2)
            for (int j = 0; j < 32; ++j) {
                int shift = j >= 16 ? 4 : 0;
                codes[16 * b + j] =
                    ((p[17 * b + 1 + j % 16] >> shift) & 15) | ((p[17 * b + 18 + j % 16] >> shift) << 4);
            }
    }
};

inline __m512i unpack3(const uint8_t* p, const Book& a, const Book& b) {
    // 24 input bytes -> 8 lanes containing 3 bytes -> eight 3-bit indices per lane.
    static constexpr auto indices = [] {
        std::array<uint8_t, 64> x{};
        for (int i = 0; i < 64; ++i) x[i] = 3 * (i / 8) + (i % 8) % 3;
        return x;
    }();
    const auto bytes = _mm512_maskz_loadu_epi8(0xffffffu, p);
    const auto lanes = _mm512_permutexvar_epi8(_mm512_loadu_si512(indices.data()), bytes);
    const auto shifts = _mm512_set1_epi64(0x15120f0c09060300LL);
    auto codes = _mm512_multishift_epi64_epi8(shifts, lanes);
    codes = _mm512_and_si512(codes, _mm512_set1_epi8(7));
    codes = _mm512_mask_add_epi8(codes, 0xffffffff00000000ULL, codes, _mm512_set1_epi8(8));
    auto lut =
        _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)a.data()), _mm_loadl_epi64((const __m128i*)b.data()));
    return _mm512_shuffle_epi8(_mm512_broadcast_i32x4(lut), codes);
}

inline __m512i unpack4(const uint8_t* p) {
    const auto q = _mm256_loadu_si256((const __m256i*)p);
    const auto all = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1);
    const auto lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    return _mm512_shuffle_epi8(_mm512_broadcast_i32x4(lut), _mm512_and_si512(all, _mm512_set1_epi8(15)));
}

inline float reduce(__m512 a) {
    auto x = _mm256_add_ps(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps(a, 1));
    auto y = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    y = _mm_add_ps(y, _mm_movehl_ps(y, y));
    return _mm_cvtss_f32(_mm_add_ss(y, _mm_movehdup_ps(y)));
}

enum Mode { native, split4, compact4, adaptive3, ans4, ans32, modes };
constexpr const char* names[] = {"basalt", "split4", "compact4", "adaptive3", "ans4", "ans32"};

template <Mode mode>
void run(const Matrix& m, const Dictionary& d, const Input& a, int begin, int end, float* out) {
    constexpr int stride = Scales::rows;
    if constexpr (mode == ans4 || mode == ans32) {
        const void* act = a.q;
        alignas(64) uint8_t tmp[stride * N / 32 * 17];
        for (int r = begin; r < end; r += stride) {
            if constexpr (mode == ans4)
                m.stream->decode(tmp, m.exact, *m.entropy, m.width * stride, r / stride, r / stride + 1);
            else
                m.vector_stream->decode(tmp, m.exact, *m.entropy, m.width * stride, r / stride);
            float* dst = out + r;
            basalt::kernels::cpu::mxfp4_512_down_rows(tmp, m.width * 17, m.width * 32, &act, 1, &dst, 0, stride);
        }
        return;
    }
    if constexpr (mode == native) {
        const void* act = a.q;
        basalt::kernels::cpu::mxfp4_512_down_rows(m.src, m.width * 17, m.width * 32, &act, 1, &out, begin, end);
        return;
    }
    for (int r = begin; r < end; r += stride) {
        uint8_t scales[stride * N / 32];
        uint32_t next = 0;
        if constexpr (mode == compact4) m.exact.restore(r / stride, scales);
        if constexpr (mode == adaptive3) next = m.low.starts[r / stride];
        for (int j = 0; j < stride; ++j) {
            __m512 sum = _mm512_setzero_ps();
            for (int k = 0; k < m.width; k += 2) {
                int i = (r + j) * m.width + k;
                __m512i w;
                uint8_t e[2];
                if constexpr (mode == adaptive3) {
                    int s = m.low.tags[i], t = m.low.tags[i + 1];
                    if (s == 127 || t == 127) {
                        alignas(64) int8_t raw[64];
                        m.low.decode_pair(i, next, d, raw, e);
                        w = _mm512_load_si512(raw);
                    } else {
                        w = unpack3(&m.low.payload[i * 12], d.tab[s >> 7].books[s & 127],
                                    d.tab[t >> 7].books[t & 127]);
                        e[0] = 120 + (s >> 7);
                        e[1] = 120 + (t >> 7);
                    }
                } else {
                    w = unpack4(&m.codes[i * 16]);
                    if constexpr (mode == split4) {
                        e[0] = m.exponents[i];
                        e[1] = m.exponents[i + 1];
                    } else {
                        e[0] = scales[j * m.width + k];
                        e[1] = scales[j * m.width + k + 1];
                    }
                }
                constexpr int adjust = mode == adaptive3 ? 4 : 1;
                auto exp = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(e[0] - adjust),
                                                   _mm512_set1_epi32(e[1] - adjust));
                auto scale = _mm512_castsi512_ps(_mm512_slli_epi32(exp, 23));
                auto v = a.pair[k / 2];
                auto signed_v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(w), _mm512_setzero_si512(), v);
                auto dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(w), signed_v);
                sum = _mm512_fmadd_ps(_mm512_mul_ps(a.scales[k / 2], scale), _mm512_cvtepi32_ps(dot), sum);
            }
            out[r + j] = reduce(sum);
        }
    }
}

using Kernel = decltype(&run<native>);
constexpr Kernel kernels[] = {run<native>, run<split4>, run<compact4>, run<adaptive3>, run<ans4>, run<ans32>};

void check(Matrix& m, const Dictionary& d, const Input& a) {
    int rows = blocks / m.width;
    std::vector<float> original(rows), result(rows);
    for (int i = 0; i < blocks;) {
        uint32_t next = m.low.starts[i / (Scales::rows * m.width)];
        int stop = i + Scales::rows * m.width;
        for (; i < stop; i += 2) {
            alignas(64) int8_t v[64];
            uint8_t exp[2];
            m.low.decode_pair(i, next, d, v, exp);
            if (exp[0] != m.src[17 * i] || exp[1] != m.src[17 * (i + 1)] ||
                std::memcmp(&m.reference[i * 32], v, 64)) {
                std::fprintf(stderr, "scalar mismatch block %d\n", i);
                std::abort();
            }
            int s = m.low.tags[i], t = m.low.tags[i + 1];
            if (s == 127 || t == 127) continue;
            auto av = unpack3(&m.low.payload[i * 12], d.tab[s >> 7].books[s & 127], d.tab[t >> 7].books[t & 127]);
            _mm512_store_si512(v, av);
            if (std::memcmp(&m.reference[i * 32], v, 64)) {
                std::fprintf(stderr, "vector mismatch block %d tag %d/%d\n", i, s, t);
                for (int j = 0; j < 64; ++j) std::fprintf(stderr, "%d/%d ", m.reference[i * 32 + j], v[j]);
                std::abort();
            }
        }
    }
    run<native>(m, d, a, 0, rows, original.data());
    run<adaptive3>(m, d, a, 0, rows, result.data());
    // An independent sum using the int8 reference produced before bit packing.
    for (int r = 0; r < rows; ++r) {
        double expected = 0;
        for (int k = 0; k < m.width; ++k) {
            int b = r * m.width + k, dot = 0;
            for (int j = 0; j < 32; ++j) dot += m.reference[b * 32 + j] * a.q[k].v[j];
            expected += std::ldexp(double(dot) * a.scale(k), m.src[b * 17] - 131);
        }
        if (std::abs(result[r] - expected) > 1e-5 * (1 + std::abs(expected))) {
            std::fprintf(stderr, "3-bit output mismatch at row %d: %.15g vs %.15g\n", r, result[r], expected);
            std::abort();
        }
    }
    m.reference.clear();
    m.reference.shrink_to_fit();
    for (Mode mode : {split4, compact4, ans4, ans32}) {
        if (mode >= ans4 && !m.entropy) continue;
        kernels[mode](m, d, a, 0, rows, result.data());
        if (std::memcmp(original.data(), result.data(), rows * sizeof(float)) != 0) {
            for (int j = 0; j < rows; ++j)
                if (original[j] != result[j]) {
                    std::fprintf(stderr, "%s mismatch row %d: %.15g vs %.15g\n", names[mode], j, result[j],
                                 original[j]);
                    break;
                }
            std::abort();
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6)
        throw std::runtime_error("bench DIRECTORY BOOKS MATRICES_PER_SHAPE THRESHOLD [CONTEXT_TABLES]");
    std::unique_ptr<Model> entropy;
    if (argc == 6) {
        std::ifstream input(argv[5]);
        Model exact(input);
        entropy = std::make_unique<Model>(input);
        if (entropy->label != "ctx_zero") throw std::runtime_error("expected ctx_zero table");
    }
    const int num = entropy ? modes : ans4;
    Dictionary d(argv[2]);
    int size = std::stoi(argv[3]);
    unsigned threshold = std::stoul(argv[4]);
    if (size < 4 || size % 4) throw std::runtime_error("use a multiple of four");
    std::vector<std::unique_ptr<Layer>> inputs;
    for (int l = 0; l < layers; ++l) inputs.push_back(std::make_unique<Layer>(argv[1], l));
    for (int n : {N, F}) {
        std::vector<std::unique_ptr<Matrix>> matrices(size);
        Input a(n);
#pragma omp parallel for num_threads(24)
        for (int i = 0; i < size; ++i) {
            int l = (i * 13) % layers, e = 16 + (i * 137) % 368;
            auto p = inputs[l]->matrix(e, n == N ? (i / 2) % 2 : 2);
            matrices[i] = std::make_unique<Matrix>(p, n, d, threshold, entropy.get());
            check(*matrices[i], d, a);
        }
        std::vector<float> results(size * weights / n);
        for (int nt : {1, 23}) {
            if (entropy && nt == 1) continue;
            for (int rep = -1; rep < 12; ++rep)
                for (int z = 0; z < num; ++z) {
                    int mode = ((rep + 1) + (rep % 2 ? num - z : z)) % num;
                    auto start = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(nt)
                    {
                        if (omp_get_num_threads() != nt) std::abort();
                        int rank = omp_get_thread_num();
                        int rows = weights / n;
                        int groups = 4 * rows / Scales::rows;
                        for (int i = 0; i < size; i += 4) {
                            int g = groups * rank / nt, end = groups * (rank + 1) / nt;
                            while (g < end) {
                                int index = g * Scales::rows / rows;
                                int lo = g * Scales::rows % rows;
                                int hi = std::min(rows, end * Scales::rows - index * rows);
                                kernels[mode](*matrices[i + index], d, a, lo, hi,
                                              results.data() + (i + index) * rows);
                                g += (hi - lo) / Scales::rows;
                            }
                        }
                    }
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    double check_sum = std::accumulate(results.begin(), results.end(), 0.);
                    if (rep >= 0)
                        std::printf("{\"columns\":%d,\"threads\":%d,\"rep\":%d,\"kernel\":\"%s\",\"matrices\":%d,"
                                    "\"ms\":%.7f,\"checksum\":%.12g}\n",
                                    n, nt, rep, names[mode], size, 1e3 * sec, check_sum);
                }
            std::fflush(stdout);
        }
    }
}
