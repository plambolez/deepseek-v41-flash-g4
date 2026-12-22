#include "layer_trace.hpp"
#include "device.hpp"
#include "row_decode.cuh"
#include "format.hpp"
#include "host.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fastmx {
namespace {
struct Batch {
    const uint8_t* src[36];
};
struct Params {
    unsigned length, bits, width;
    unsigned lut[3][2];
};
Params params;
__device__ unsigned codes[3 * 4096];

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__device__ __forceinline__ unsigned spread(unsigned x) {
    x = (x | (x << 4)) & 0x0f0f;
    return (x | (x << 2)) & 0x3333;
}

// Each warp owns one independently decodable sequence. 32 lanes advance together.
// Buffer mode stages the next 512 bytes while the current chunk is consumed.
template <int Width, int Bits, int Warps, bool Buffer> __global__ void restore(Batch batch, uint8_t* dst, Params p) {
    constexpr int size = 1 << Bits;
    extern __shared__ unsigned tab[];
    __shared__ uint4 ring[Warps][Buffer ? 96 : 1];
    constexpr unsigned mask = 0xffffffff;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (unsigned j = threadIdx.x; j < 3 * size; j += 32 * Warps)
        tab[j] = codes[(j >> Bits) * 4096 + (j & (size - 1))];
    unsigned group = blockIdx.x * Warps + warp;
    const auto src = batch.src[blockIdx.y];
    auto h = reinterpret_cast<const Header*>(src);
    const auto offsets = reinterpret_cast<const unsigned*>(src + h->offsets);
    unsigned start = offsets[group], end = offsets[group + 1];
    auto words = reinterpret_cast<const uint16_t*>(src + start + 128);
    unsigned state = reinterpret_cast<const unsigned*>(src + start)[lane];
    unsigned pos = 0, loaded = 0;
    auto fetch = [&](unsigned chunk) {
        unsigned idx = chunk * 32 + lane;
        ring[warp][idx % 96] =
            start + 128 + 16 * idx < end ? reinterpret_cast<const uint4*>(words)[idx] : make_uint4(0, 0, 0, 0);
    };
    if constexpr (Buffer) {
        fetch(0);
        fetch(1);
        loaded = 2;
    }
    __syncthreads();
    unsigned begin = group * p.length;
    auto dest = dst + blockIdx.y * bytes + begin * 17;
    auto flags = src + h->flags + begin / 4;
    auto raw = src + h->raw + begin * 8;
    unsigned ctxword = 0;
    for (unsigned i = 0; i < p.length / Width; ++i) {
        if constexpr (Buffer) {
            if ((i & 7) == 0 && pos >= (loaded - 1) * 256) {
                fetch(loaded++);
                __syncwarp();
            }
        }
        // At most eight 32-lane advances per 256-word chunk.
        if ((i & 31) == 0) {
            if constexpr (Width == 4)
                ctxword = flags[i + lane];
            else
                ctxword = flags[(i + lane) / 2] >> (4 * (lane & 1));
        }
        unsigned c = (__shfl_sync(mask, ctxword, i & 31) >> (2 * (lane / (32 / Width)))) & 3;
        c = min(c, 2u);
        unsigned info = tab[c * size + (state & (size - 1))];
        state = (state >> Bits) * ((info >> 12) & 4095) + (info & 4095);
        unsigned refill = __ballot_sync(mask, state < 65536);
        unsigned at = pos + __popc(refill & ((1u << lane) - 1));
        if (state < 65536) {
            unsigned next;
            if constexpr (Buffer)
                next = reinterpret_cast<uint16_t*>(ring[warp])[at % 768];
            else
                next = at < (end - start - 128) / 2 ? words[at] : 0;
            state = (state << 16) | next;
        }
        pos += __popc(refill);
        unsigned val = info >> 24;
        unsigned exp = 120 + (c == 1);
        if constexpr (Width == 4) {
            unsigned literal = spread(raw[32 * i + lane]);
            unsigned indexes = (spread(val) << 1) | (literal & 0x1111);
            unsigned mag = __byte_perm(p.lut[c][0], p.lut[c][1], indexes);
            mag = (mag | (mag >> 4)) & 0xff00ff;
            val = (mag | (mag >> 8)) & 65535;
            val |= (literal & 0x2222) << 2;
            // Each pair of 17-byte blocks forms 17 aligned halfwords.
            unsigned prev = __shfl_up_sync(mask, val, 1);
            auto out = reinterpret_cast<uint16_t*>(dest + i * 68) + (lane / 16) * 17;
            int k = lane % 16;
            out[k] = k < 8 ? (val << 8) | (k ? prev >> 8 : exp) : (k == 8 ? ((exp << 8) | (prev >> 8)) : prev);
            if (k == 15) out[16] = val;
        } else {
            auto out = dest + i * 34 + (lane / 16) * 17;
            if ((lane & 15) == 0) out[0] = exp;
            out[(lane & 15) + 1] = val;
        }
    }
}

// The published 2-1024-10 archive has 512 transitions per lane.
// A warp holds eight steps of context flags per lane in each of two
// registers. Stage two 256-word pages and prefetch the third in registers.
// The wrap uses a mask. With twelve warps the ring and tables together
// occupy 24 KiB of shared memory per block.
template <int Warps, bool Shuffle> __global__ void paired(Batch batch, uint8_t* dst) {
    constexpr unsigned mask = 0xffffffffu;
    constexpr int length = 1024, size = 1024;
    static_assert(blocks % (length * Warps) == 0);
    __shared__ unsigned tab[3 * size];
    __shared__ uint4 ring[Warps][64];
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned group = blockIdx.x * Warps + warp;
    const auto* src = batch.src[blockIdx.y];
    const auto* h = reinterpret_cast<const Header*>(src);
    const auto* offsets = reinterpret_cast<const unsigned*>(src + h->offsets);
    unsigned start = offsets[group], end = offsets[group + 1];
    unsigned state = reinterpret_cast<const unsigned*>(src + start)[lane];
    const auto* words = reinterpret_cast<const uint4*>(src + start + 128);
    uint2 flags = reinterpret_cast<const uint2*>(src + h->flags + group * (length / 4))[lane];
    auto* out = dst + blockIdx.y * bytes + group * (length * 17) + (lane >> 4) * 17;
    for (unsigned j = threadIdx.x; j < 3 * size; j += 32 * Warps)
        tab[j] = codes[(j >> 10) * 4096 + (j & 1023)];
    auto fetch = [&](unsigned page) {
        unsigned idx = page * 32 + lane;
        return start + 128 + idx * 16 < end ? words[idx] : make_uint4(0, 0, 0, 0);
    };
    ring[warp][lane] = fetch(0);
    ring[warp][32 + lane] = fetch(1);
    uint4 ahead = fetch(2);
    __syncthreads();
    unsigned pos = 0, loaded = 2;
    const auto* queue = reinterpret_cast<const uint16_t*>(ring[warp]);
    unsigned lower = (1u << lane) - 1;
    for (unsigned tile = 0; tile < length / 16; ++tile) {
        // At most eight 32-lane advances per tile. The warp has consumed
        // the page it replaces, even if the previous tile crossed a page.
        if (pos >= (loaded - 1) * 256) {
            __syncwarp();
            ring[warp][(loaded & 1) * 32 + lane] = ahead;
            ahead = fetch(++loaded);
            __syncwarp();
        }
        unsigned ctx = __shfl_sync(mask, (tile & 1) ? flags.y : flags.x, tile >> 1) >> (2 * (lane >> 4));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned c = min((ctx >> (4 * j)) & 3, 2u);
            unsigned info = tab[c * size + (state & 1023)];
            // Small batches are latency limited. Read all candidate
            // refill words in parallel with the table lookup, then select.
            unsigned next;
            if constexpr (Shuffle) next = queue[(pos + lane) & 511];
            state = (state >> 10) * ((info >> 12) & 4095) + (info & 4095);
            unsigned refill = __ballot_sync(mask, state < 65536);
            unsigned rank = __popc(refill & lower);
            if constexpr (Shuffle) next = __shfl_sync(mask, next, rank);
            else next = queue[(pos + rank) & 511];
            if (state < 65536) state = (state << 16) | next;
            pos += __popc(refill);
            if (!(lane & 15)) out[j * 34] = 120 + (c == 1);
            out[j * 34 + (lane & 15) + 1] = info >> 24;
        }
        out += 8 * 34;
    }
}

// A decode lane holds eight codes (16 values). Transpose half blocks
// in shared memory to write complete 17-byte native blocks for MMQ.
template<bool GU>
__global__ void restore_rows(Batch batch, uint8_t* dst) {
    __shared__ row::Page<GU> page;
    __shared__ unsigned tile[row::warps][68];
    row::Decoder<GU> d;
    d.init(page, batch.src[blockIdx.y], codes, 4096);
    auto* out = reinterpret_cast<unsigned*>(dst + blockIdx.y * bytes + (d.base + d.warp * d.length) * 17);
    auto* buf = tile[d.warp];
#pragma unroll 1
    for (unsigned b = 0; b < d.length; b += 16) {
        unsigned e;
        const uint2 w = d.next(page, b, e);
        auto* block = reinterpret_cast<uint8_t*>(buf) + 17 * (d.lane / 2);
        if (!(d.lane & 1)) block[0] = e;
        auto* raw = block + 1 + 8 * (d.lane & 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            raw[j] = w.x >> (8 * j);
            raw[4 + j] = w.y >> (8 * j);
        }
        __syncwarp();
        out[d.lane] = buf[d.lane];
        out[d.lane + 32] = buf[d.lane + 32];
        if (d.lane < 4) out[d.lane + 64] = buf[d.lane + 64];
        out += 68;
        __syncwarp();
    }
}

__global__ void patch(Batch batch, uint8_t* dst) {
    auto src = batch.src[blockIdx.y];
    auto h = reinterpret_cast<const Header*>(src);
    auto patches = reinterpret_cast<const unsigned*>(src + h->patch);
    for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < h->nfix; j += gridDim.x * blockDim.x) {
        unsigned v = patches[j];
        dst[blockIdx.y * bytes + 17 * (v >> 8)] = uint8_t(v);
    }
}

// One CTA owns an entire CPU1 scale-exception group. One lane unzips
// four MXFP4 blocks, then the warp writes 32 * 68 bytes contiguously.
// The groups in both projections contain whole warps of four-block units.
__global__ void compact(Batch batch, uint8_t* dst) {
    constexpr int threads = 128;
    constexpr unsigned mask = 0x0f0f0f0f;
    static_assert(host::gu_group % 128 == 0 && host::down_group % 128 == 0);
    __shared__ unsigned tile[threads * 17];
    const auto* src = batch.src[blockIdx.y];
    const unsigned g = blockIdx.x;
    const bool gu = g < 2 * host::gu_groups;
    const unsigned first = gu ? g * host::gu_group
                              : 2 * host::matrix + (g - 2 * host::gu_groups) * host::down_group;
    const unsigned n = gu ? host::gu_group : host::down_group;
    const auto* input = reinterpret_cast<const uint4*>(src + host::codes) + first;
    auto* out = dst + blockIdx.y * bytes + first * 17;
    const auto* dir = reinterpret_cast<const unsigned*>(src + host::starts);
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x - lane;
    for (unsigned i = threadIdx.x; i < n / 4; i += threads) {
        unsigned b[16];
        const unsigned flags = src[host::flags + first / 8 + i / 2] >> ((i & 1) * 4);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint4 x = input[4 * i + 2 * j], y = input[4 * i + 2 * j + 1];
            const unsigned lo[] = {x.x, x.y, x.z, x.w};
            const unsigned hi[] = {y.x, y.y, y.z, y.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                b[4 * j + k] = (lo[k] & mask) | ((hi[k] & mask) << 4);
                b[8 + 4 * j + k] = ((lo[k] >> 4) & mask) | (hi[k] & ~mask);
            }
        }
        unsigned* row = tile + 17 * threadIdx.x;
        unsigned tail = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const unsigned shift = 8 * (j + 1);
            tail |= (120 + ((flags >> j) & 1)) << (8 * j);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned x = b[4 * j + k];
                row[4 * j + k] = tail | (x << shift);
                tail = x >> (32 - shift);
            }
        }
        row[12] = tail | ((120 + ((flags >> 3) & 1)) << 24);
#pragma unroll
        for (int k = 0; k < 4; ++k) row[13 + k] = b[12 + k];
        __syncwarp();
        auto* next = reinterpret_cast<unsigned*>(out) + 17 * (i - lane);
#pragma unroll
        for (int k = 0; k < 17; ++k) next[32 * k + lane] = tile[warp * 17 + 32 * k + lane];
        __syncwarp();
    }
    // Both the data and the exception offsets were checked by host_valid.
    __syncthreads();
    for (unsigned k = dir[g] + 2 * threadIdx.x; k < dir[g + 1]; k += 2 * threads) {
        unsigned v = *reinterpret_cast<const uint16_t*>(src + k);
        out[17 * (v >> 4)] = 116 + (v & 15);
    }
}

template <int W, int B, int Warps, bool Buffer> void launch(Batch batch, uint8_t* dst, int count, cudaStream_t st) {
    dim3 grid(blocks / params.length / Warps, count);
    if constexpr (B == 12) {
        static const bool configured = [] {
            check(
                cudaFuncSetAttribute(restore<W, B, Warps, Buffer>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
            return true;
        }();
        (void)configured;
    }
    restore<W, B, Warps, Buffer><<<grid, Warps * 32, 12 * (1 << B), st>>>(batch, dst, params);
}

template <int W, int B> void dispatch(Batch batch, uint8_t* dst, int count, cudaStream_t st, int variant) {
    // All supported stream counts are multiples of four.
    if (variant == 0)
        launch<W, B, 4, true>(batch, dst, count, st);
    else if (variant == 1)
        launch<W, B, 4, false>(batch, dst, count, st);
    else if constexpr (B < 12) {
        if (blocks % (params.length * 8) != 0) throw std::invalid_argument("8 warps require shorter groups");
        launch<W, B, 8, true>(batch, dst, count, st);
    } else
        throw std::invalid_argument("unsupported kernel variant");
}
} // namespace

void compact_unpack(const uint8_t* const* src, uint8_t* dst, int count, void* stream) {
    if (!count) return;
    if (count < 0 || count > 36) throw std::invalid_argument("invalid compact batch");
    Batch batch{};
    for (int i = 0; i < count; ++i) batch.src[i] = src[i];
    auto st = static_cast<cudaStream_t>(stream);
    mxtrace::Span measure("compact_unpack", st, size_t(count) * bytes);
    compact<<<dim3(host::groups, count), 128, 0, st>>>(batch, dst);
    check(cudaPeekAtLastError());
}

void gpu_init(const char* root) {
    Tables t;
    std::ifstream in(std::string(root) + "/tables.bin", std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&t), sizeof(t)) || !valid_tables(t))
        throw std::runtime_error("invalid GPU table file");
    params = {t.length, t.bits, t.width, {}};
    for (int c = 0; c < 3; ++c)
        for (int j = 0; j < 2; ++j)
            params.lut[c][j] = t.lut[c][j];
    check(cudaMemcpyToSymbol(codes, t.decode, sizeof(t.decode)));
}

void gpu_unpack(const uint8_t* const* src, uint8_t* dst, int count, void* stream) {
    if (!count) return;
    if (count < 0 || count > 36 || !params.length) throw std::invalid_argument("invalid GPU batch");
    Batch batch{};
    for (int i = 0; i < count; ++i)
        batch.src[i] = src[i];
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    static const int variant = [] {
        const char* v = std::getenv("FASTMX_KERNEL");
        if (!v) return 0;
        if (*v < '0' || *v > '3' || v[1]) throw std::invalid_argument("invalid FASTMX_KERNEL");
        return *v - '0';
    }();
    mxtrace::Span restore_timer("restore", st, size_t(count)*bytes);
#define DISPATCH(w, b)                                                                                                 \
    if (params.width == w && params.bits == b) dispatch<w, b>(batch, dst, count, st, variant)
    if (params.length == row::gu) {
        restore_rows<true><<<dim3(row::Page<true>::grid, count), row::threads, 0, st>>>(batch, dst);
        restore_rows<false><<<dim3(row::Page<false>::grid, count), row::threads, 0, st>>>(batch, dst);
        check(cudaPeekAtLastError());
        return;
    }
    if (variant == 3) {
        if (params.width != 2 || params.bits != 10 || params.length != 1024)
            throw std::invalid_argument("expected paired 2-1024-10 archive");
        if (count <= 3)
            paired<4, true><<<dim3(blocks / 1024 / 4, count), 128, 0, st>>>(batch, dst);
        else
            paired<12, false><<<dim3(blocks / 1024 / 12, count), 384, 0, st>>>(batch, dst);
    } else {
        DISPATCH(2, 9);
        DISPATCH(2, 10);
        DISPATCH(2, 11);
        DISPATCH(2, 12);
        DISPATCH(4, 9);
        DISPATCH(4, 10);
        DISPATCH(4, 11);
        DISPATCH(4, 12);
    }
#undef DISPATCH
    restore_timer.end();
    check(cudaPeekAtLastError());
    { mxtrace::Span measure("patch", st, 0); patch<<<dim3(32, count), 128, 0, st>>>(batch, dst); }
    check(cudaPeekAtLastError());
}
} // namespace fastmx
