// Single-G4 paired FMX1. A CTA ends on both a rANS group boundary and
// an MXFP4 row boundary. Only row fragments cross warps, in shared memory.
// All products and the final reduction follow Basalt's native Split<39>.
#include "fused.hpp"
#include "row_decode.cuh"
#include "host.hpp"
#include "layer_trace.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

namespace fastmx {
namespace {
constexpr int N = 5120, F = 2304, group_size = 1024;
constexpr unsigned mask = 0xffffffffu;
alignas(16) __device__ unsigned decode[3 * 1024];
bool aligned_rows;

struct alignas(4) Q8 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q8) == 36);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Same doubled E2M1 table and byte order as iq_kernels_vecdot.cuh.
__device__ __forceinline__ int2 unpack(unsigned word) {
    const unsigned select = 0x32103210u | ((word & 0x88888888u) >> 1);
    unsigned tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned k = word >> (16 * i);
        const unsigned pos = __byte_perm(0x03020100, 0x0c080604, k);
        const unsigned neg = __byte_perm(0xfdfeff00, 0xf4f8fafc, k);
        tmp[i] = __byte_perm(pos, neg, select >> (16 * i));
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ int dot(int2 a, int2 b, const Q8* x, int half_row) {
    const int* q = reinterpret_cast<const int*>(x->qs) + half_row * 2;
    int v = __dp4a(a.x, __ldg(q), 0);
    v = __dp4a(a.y, __ldg(q + 4), v);
    v = __dp4a(b.x, __ldg(q + 1), v);
    return __dp4a(b.y, __ldg(q + 5), v);
}

// Each lane keeps one half-block accumulator per activation, just as
// in the native 32-lane row dot. A 72-block row can start half a warp
// into the current tile. The XOR-16 addition joins the same lane pairs.
template<int K, int NC>
__device__ __forceinline__ void apply_tile(uint2 w, int base, int warp_start, int row_base, int lane,
                                           const uint8_t* scales, const Q8* q, const Group& group,
                                           float (&acc)[NC], float* gate, float* up, float* out) {
    constexpr bool gu = K == N / 32;
    const int row = base / K;
    const int col = base % K;
    const int k = col + lane / 2;
    const bool wrapped = k >= K;
    const bool last = col + 16 >= K;
    const int block = wrapped ? k - K : k;
    const auto a = unpack(w.x), b = unpack(w.y);
    const float d = mxfp4_scale(scales[base + lane / 2]);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (NC > 1 && c >= group.count) continue;
        const int e = group.first + c;
        const Q8* x = q + (gu ? group.token[c] : e) * K + block;
        const int value = dot(a, b, x, lane & 1);
        const float dx = d * __low2float(__ldg(&x->ds));
        float old = acc[c];
        acc[c] = (wrapped ? 0.f : old) + dx * value;
        if (last) {
            float sum = wrapped ? old : acc[c];
            if (!wrapped) acc[c] = 0;
            if (row * K >= warp_start) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(mask, sum, o);
                if (!lane) {
                    const int r = row_base + row;
                    if constexpr (gu) {
                        if (r < F) gate[e * F + r] = sum;
                        else up[e * F + r - F] = sum;
                    } else {
                        out[group.dst[c] * N + r] = sum;
                    }
                }
            }
        }
    }
}

template<int K, int NC>
__global__ void products(const __grid_constant__ Groups plan, const Q8* q, float* gate, float* up, float* out) {
    constexpr bool gu = K == N / 32;
    constexpr int warps = gu ? 5 : 9;
    constexpr int rows = warps * group_size / K;
    constexpr int edge_tiles = gu ? 8 : 4;
    static_assert(rows * K == warps * group_size && (gu ? 2 * F : N) % rows == 0);
    __shared__ unsigned tab[3 * 1024];
    __shared__ uint4 ring[warps][64];
    __shared__ uint8_t scales[warps * group_size];
    __shared__ uint2 tile[warps][32];
    __shared__ uint2 edge[warps - 1][edge_tiles][32];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const auto& group = plan.expert[blockIdx.y];
    const uint8_t* src = group.paired;
    const auto* h = reinterpret_cast<const Header*>(src);
    const int first = (gu ? 0 : 2 * (N / 32) * F / group_size) + blockIdx.x * warps;
    const int idx = first + warp;
    const auto* offsets = reinterpret_cast<const unsigned*>(src + h->offsets);
    unsigned start = offsets[idx], end = offsets[idx + 1];
    unsigned state = reinterpret_cast<const unsigned*>(src + start)[lane];
    const auto* words = reinterpret_cast<const uint4*>(src + start + 128);
    uint2 flags = reinterpret_cast<const uint2*>(src + h->flags + idx * 256)[lane];
    const unsigned* patches = reinterpret_cast<const unsigned*>(src + h->patch);
    const unsigned base = first * group_size;
    // Warp-cooperative lower_bound needs only 3 dependent loads in the
    // typical list. A thread never probes beyond the exception count.
    unsigned lo = 0, hi = h->nfix;
    while (lo < hi) {
        const unsigned step = (hi - lo + 31) / 32;
        const unsigned probe = min(hi, lo + (lane + 1) * step) - 1;
        const unsigned seen = __ballot_sync(mask, (patches[probe] >> 8) < base);
        lo = min(hi, lo + step * __popc(seen));
        hi = min(hi, lo + step);
        if (step == 1) break;
    }
    auto fetch = [&](unsigned page) {
        unsigned i = page * 32 + lane;
        return start + 128 + i * 16 < end ? words[i] : make_uint4(0, 0, 0, 0);
    };
    ring[warp][lane] = fetch(0);
    ring[warp][32 + lane] = fetch(1);
    uint4 ahead = fetch(2);
    for (unsigned j = threadIdx.x; j < 3072; j += 32 * warps) tab[j] = decode[j];
    // The two-bit contexts encode scale 121 only in context 1. Other
    // exponents are sparse exceptions to 120, sorted by block number.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned f = (j < 4 ? flags.x : flags.y) >> (8 * (j & 3));
        unsigned m = f & ~(f >> 1) & 0x55;
        unsigned bits = (m & 1) | ((m & 4) << 6) | ((m & 16) << 12) | ((m & 64) << 18);
        reinterpret_cast<unsigned*>(scales + warp * 1024)[lane * 8 + j] = 0x78787878u + bits;
    }
    __syncthreads();
    for (unsigned j = lo + threadIdx.x; j < h->nfix; j += 32 * warps) {
        unsigned p = patches[j];
        unsigned b = (p >> 8) - base;
        if (b >= group_size * warps) break;
        scales[b] = p & 255;
    }
    __syncthreads();

    float acc[NC]{};
    unsigned pos = 0, loaded = 2;
    const auto* queue = reinterpret_cast<const uint16_t*>(ring[warp]);
    const unsigned lower = (1u << lane) - 1;
    const int warp_start = warp * group_size;
    const int missing = (K - warp_start % K) % K;
    const int row_base = blockIdx.x * rows;
    for (unsigned i = 0; i < 64; ++i) {
        if (pos >= (loaded - 1) * 256) {
            __syncwarp();
            ring[warp][(loaded & 1) * 32 + lane] = ahead;
            ahead = fetch(++loaded);
            __syncwarp();
        }
        unsigned ctx = __shfl_sync(mask, (i & 1) ? flags.y : flags.x, i >> 1) >> (2 * (lane >> 4));
        auto* raw = reinterpret_cast<uint8_t*>(tile[warp]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned c = min((ctx >> (4 * j)) & 3, 2u);
            unsigned info = tab[c * 1024 + (state & 1023)];
            unsigned next = queue[(pos + lane) & 511];
            state = (state >> 10) * ((info >> 12) & 4095) + (info & 4095);
            unsigned refill = __ballot_sync(mask, state < 65536);
            unsigned rank = __popc(refill & lower);
            next = __shfl_sync(mask, next, rank);
            if (state < 65536) state = (state << 16) | next;
            pos += __popc(refill);
            raw[32 * j + lane] = info >> 24;
        }
        __syncwarp();
        const uint2 w = tile[warp][lane];
        __syncwarp();
        // Send the portion completing the preceding warp's last row. No
        // floating point partial sums are regrouped across a group boundary.
        if (int(i * 16) < missing) {
            edge[warp - 1][i][lane] = w;
            if (int((i + 1) * 16) <= missing) continue;
        }
        apply_tile<K>(w, warp_start + i * 16, warp_start, row_base, lane, scales, q, group, acc, gate, up, out);
    }
    __syncthreads();
    const int after = warp_start + group_size;
    const int rest = (K - after % K) % K;
    for (int t = 0; t * 16 < rest; ++t)
        apply_tile<K>(edge[warp][t][lane], after + t * 16, warp_start, row_base, lane, scales, q, group, acc, gate, up, out);
}

// A whole GU row or two consecutive down rows per warp. The second
// down row starts at lane 16. XOR-16 is the first native reduction step,
// so exchanging the two half warps leaves the same reduction tree.
// Sixteen warps share the lookup table. On SM120 the launch bound
// leaves registers for three blocks while fully unrolling the row.
constexpr unsigned dot_warps = 16, dot_threads = 32 * dot_warps;

template<bool GU, int NC>
__global__ __launch_bounds__(dot_threads, 3) void row_products(
        const __grid_constant__ Groups plan, const Q8* q, float* gate, float* up, float* out) {
    constexpr unsigned K = (GU ? N : F) / 32;
    __shared__ row::Page<GU, dot_warps> page;
    const auto& group = plan.expert[blockIdx.y];
    row::Decoder<GU, dot_warps> d;
    d.init(page, group.paired, decode, 1024);
    const unsigned first = (blockIdx.x * dot_warps + d.warp) * (GU ? 1 : 2);
    float acc[NC]{};
#pragma unroll
    for (unsigned b = 0; b < d.length; b += 16) {
        unsigned exponent;
        const uint2 w = d.next(page, b, exponent);
        const int2 a = unpack(w.x), v = unpack(w.y);
        const float scale = mxfp4_scale(exponent);
        const unsigned col = b % K;
        unsigned k = col + d.lane / 2;
        const bool wrap = k >= K;
        if (wrap) k -= K;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            // Every group has one input. Stop at its actual width even
            // when another expert selected a wider launch.
            if (c && c >= group.count) break;
            const int e = group.first + c;
            const auto* x = q + (GU ? group.token[c] : e) * K + k;
            const int value = dot(a, v, x, d.lane & 1);
            const float dx = scale * __low2float(__ldg(&x->ds));
            const float old = acc[c];
            acc[c] = (wrap ? 0.f : old) + dx * value;
            if (col + 16 >= K) {
                float sum = wrap ? old : acc[c];
                if (!wrap) acc[c] = 0;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(mask, sum, o);
                if (!d.lane) {
                    const unsigned r = first + b / K;
                    if constexpr (GU) {
                        if (r < F) gate[e * F + r] = sum;
                        else up[e * F + r - F] = sum;
                    } else out[group.dst[c] * N + r] = sum;
                }
            }
        }
    }
}

// Match the clamped SwiGLU, warp reductions and Q8_1 write convention
// used by native_expert_grouped_clamped. Only the small activations spill.
__global__ void activate(const float* gate, const float* up, float limit, Q8* q) {
    using namespace basalt::kernels;
    int i = blockIdx.x * 256 + threadIdx.x;
    float g = fminf(gate[i], limit);
    float h = __fmul_rn(g / (1.f + expf(-g)), fmaxf(fminf(up[i], limit), -limit));
    float amax = fabsf(h), sum = h;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
        sum += __shfl_xor_sync(mask, sum, o);
    }
    float d = q8_1_finite(amax / 127.f);
    q[i / 32].qs[i & 31] = q8_1_quant(h, d, amax);
    if (!(i & 31)) q[i / 32].ds = q8_1_ds(d, sum);
}

// A compact CPU1 expert occasionally runs on the card. Preserve the CPU
// Q8_0 rounding (round-to-nearest-even after 127/max), pairs of blocks,
// 16 independent FMA lanes and the order of the AVX-512 horizontal sum.
// Use the existing padded activation workspace, ignoring the Q8_1 sum.
template<bool SwiGLU>
__global__ void cpu_quantize(const float* x, const float* up, float limit, Q8* q) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float v = x[i];
    if constexpr (SwiGLU) {
        const float g = limit > 0 ? fminf(v, limit) : v;
        const float u = limit > 0 ? fmaxf(fminf(up[i], limit), -limit) : up[i];
        const float ex = __double2float_rn(exp(-double(g)));
        v = __fmul_rn(__fdiv_rn(g, 1.f + ex), u);
    }
    float max_abs = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) max_abs = fmaxf(max_abs, __shfl_xor_sync(mask, max_abs, o));
    const float inv = max_abs ? __fdiv_rn(127.f, max_abs) : 0;
    q[i / 32].qs[i & 31] = int8_t(__float2int_rn(__fmul_rn(v, inv)));
    if (!(i & 31)) q[i / 32].ds = __floats2half2_rn(__fdiv_rn(max_abs, 127.f), 0);
}

// A block owns one expert. Resolve its row count once so every dot and
// reduction below has a fixed number of inputs, even in a mixed launch.
template<bool GU, int Width = 1>
__device__ __forceinline__ void compact_product(const Group& group, const uint8_t* scales, const unsigned* weights,
                                                const Q8* x, float* gate, float* up, float* out) {
    if constexpr (Width < max_columns) {
        if (group.count > Width) return compact_product<GU, Width + 1>(group, scales, weights, x, gate, up, out);
    }
    constexpr int k = (GU ? N : F) / 32;
    const unsigned lane = threadIdx.x % 16, r = threadIdx.x / 16;
    const unsigned row = 16 * blockIdx.x + r;
    const auto* w = weights + 4 * r * k;
    float acc[Width]{};
#pragma unroll 4
    for (int j = 0; j < k; j += 4) {
        const int2 vals = unpack(w[4 * j + lane]);
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int pos = j + 2 * half_row + lane / 8;
            // The compact packet only represents exponents 116..131.
            const float scale = __uint_as_float((unsigned(scales[r * k + pos]) - 1) << 23);
#pragma unroll
            for (int c = 0; c < Width; ++c) {
                const auto* a = x + (GU ? group.token[c] : group.first + c) * k + pos;
                const int v = reinterpret_cast<const int*>(a->qs)[lane % 8];
                const int d = __dp4a(half_row ? vals.y : vals.x, v, 0);
                acc[c] = __fmaf_rn(scale * __low2float(a->ds), float(d), acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Width; ++c) {
        float sum = acc[c];
#pragma unroll
        for (int offset = 8; offset; offset >>= 1) sum += __shfl_xor_sync(mask, sum, offset, 16);
        if (!lane) {
            if constexpr (GU) {
                const int e = group.first + c;
                if (row < F) gate[e * F + row] = sum;
                else up[e * F + row - F] = sum;
            } else out[group.dst[c] * N + row] = sum;
        }
    }
}

// Expand four one-bit scale flags into the low bit of each byte.
// The common exponents are 120 and 121. The patch pass handles the rest.
__device__ __forceinline__ unsigned compact_scales(unsigned nibble) {
    return 0x78787878u | ((nibble * 0x204081u) & 0x01010101u);
}

template<bool GU>
__global__ void compact_rows(const __grid_constant__ Groups plan, const Q8* x, float* gate, float* up, float* out) {
    constexpr int k = (GU ? N : F) / 32;
    constexpr int n = 16 * k;
    const auto& group = plan.expert[blockIdx.y];
    const auto* src = group.paired;
    const int tile = (GU ? 0 : 2 * host::gu_groups) + blockIdx.x;
    const int base = (GU ? 0 : 2 * host::matrix) + blockIdx.x * n;
    __shared__ unsigned words[n / 4];
    auto* scales = reinterpret_cast<uint8_t*>(words);
    const auto* dir = reinterpret_cast<const unsigned*>(src + host::starts);
    for (unsigned j = threadIdx.x; j < n / 8; j += 256) {
        const unsigned f = src[host::flags + base / 8 + j];
        words[2 * j] = compact_scales(f & 15);
        words[2 * j + 1] = compact_scales(f >> 4);
    }
    __syncthreads();
    for (unsigned j = dir[tile] + 2 * threadIdx.x; j < dir[tile + 1]; j += 512) {
        const unsigned p = *reinterpret_cast<const uint16_t*>(src + j);
        scales[p >> 4] = 116 + (p & 15);
    }
    __syncthreads();
    const auto* weights = reinterpret_cast<const unsigned*>(src + host::codes + 16 * base);
    compact_product<GU>(group, scales, weights, x, gate, up, out);
}

template<int NC>
void launch(const Groups& p, int ng, int ne, float limit, const Q8* x, float* gate, float* rows,
            cudaStream_t st, cudaEvent_t down_ready) {
    static_assert(F % 256 == 0);
    float* up = gate + F * ne;
    auto* hq = reinterpret_cast<Q8*>(up + F * ne);
    {
        mxtrace::Span measure("fused_gu", st);
        if (aligned_rows)
            row_products<true, NC><<<dim3(row::Page<true, dot_warps>::grid, ng), dot_threads, 0, st>>>(p, x, gate, up, nullptr);
        else products<N / 32, NC><<<dim3(2 * F / 32, ng), 5 * 32, 0, st>>>(p, x, gate, up, nullptr);
        activate<<<F * ne / 256, 256, 0, st>>>(gate, up, limit, hq);
    }
    if (down_ready) {
        mxtrace::Span measure("cold_wait", st);
        check(cudaStreamWaitEvent(st, down_ready, 0));
    }
    {
        mxtrace::Span measure("fused_down", st);
        if (aligned_rows)
            row_products<false, NC><<<dim3(row::Page<false, dot_warps>::grid, ng), dot_threads, 0, st>>>(p, hq, nullptr, nullptr, rows);
        else products<F / 32, NC><<<dim3(N / 128, ng), 9 * 32, 0, st>>>(p, hq, nullptr, nullptr, rows);
    }
    check(cudaPeekAtLastError());
}
}  // namespace

void init_dots(const Tables& t) {
    if (t.bits != 10 || t.width != 2 || (t.length != 1024 && t.length != row::gu) || t.magic != gpu_magic)
        throw std::invalid_argument("fused MXFP4 requires paired 2-1024-10 or row-aligned 2-160-10");
    aligned_rows = t.length == row::gu;
    for (int i = 0; i < 3; ++i)
        check(cudaMemcpyToSymbol(decode, t.decode[i], 4096, i * 4096));
}

void paired_dots(const Groups& plan, int groups, int entries, float limit, const void* xq,
                 void* scratch, float* rows, void* stream, void* down_ready) {
    if (!groups) return;
    if (groups < 0 || groups > max_entries || entries < groups || entries > max_entries)
        throw std::invalid_argument("invalid fused expert plan");
    int n = 1;
    for (int i = 0; i < groups; ++i) n = std::max(n, plan.expert[i].count);
    if (n > max_columns) throw std::invalid_argument("invalid fused expert width");
    auto run = n == 1 ? launch<1> : n == 2 ? launch<2> : n <= 4 ? launch<4> : n <= 6 ? launch<6> : launch<8>;
    run(plan, groups, entries, limit, static_cast<const Q8*>(xq), static_cast<float*>(scratch),
        rows, static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(down_ready));
}

void compact_dots(const Groups& p, int ng, int ne, int tokens, float limit,
                  const float* x, void* scratch, float* rows, void* stream) {
    if (ng < 1 || ng > max_entries || ne < ng || ne > max_entries || tokens < 1 || tokens > max_columns)
        throw std::invalid_argument("invalid compact batch");
    int total = 0;
    for (int i = 0; i < ng; ++i) {
        const auto& g = p.expert[i];
        if (g.first != total || g.count < 1 || g.count > tokens)
            throw std::invalid_argument("invalid compact group");
        total += g.count;
    }
    if (total != ne) throw std::invalid_argument("invalid compact row count");
    auto st = static_cast<cudaStream_t>(stream);
    auto* gate = static_cast<float*>(scratch);
    float* up = gate + F * ne;
    auto* hq = reinterpret_cast<Q8*>(up + F * ne);
    auto* xq = hq + ne * (F / 32);
    cpu_quantize<false><<<tokens * N / 256, 256, 0, st>>>(x, nullptr, 0, xq);
    compact_rows<true><<<dim3(2 * F / 16, ng), 256, 0, st>>>(p, xq, gate, up, nullptr);
    cpu_quantize<true><<<ne * F / 256, 256, 0, st>>>(gate, up, limit, hq);
    compact_rows<false><<<dim3(N / 16, ng), 256, 0, st>>>(p, hq, nullptr, nullptr, rows);
    check(cudaPeekAtLastError());
}
}  // namespace fastmx
