#pragma once
#include "format.hpp"
#include <cuda_runtime.h>

// Both prefill and fused decode read the same row packet. Each warp
// restores 16 blocks at a time, already in the native dot's lane order.
namespace fastmx::row {
constexpr unsigned warps = 8, threads = warps * 32, full = 0xffffffffu;
template<bool GU, unsigned W = warps> struct Page {
    static constexpr unsigned warps = W;
    static constexpr unsigned length = GU ? gu : down;
    static constexpr unsigned grid = (GU ? gu_groups : groups - gu_groups) / warps;
    alignas(16) unsigned table[3 * 1024];
    uint4 ring[warps][64];
    alignas(4) uint8_t scales[length * warps];
};

template<bool GU, unsigned W = warps> struct Decoder {
    static_assert(W == 8 || W == 16);
    static constexpr unsigned warps = W, threads = 32 * W;
    static constexpr unsigned length = Page<GU, W>::length;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned base = (GU ? 0 : 2 * blocks / 3) + blockIdx.x * warps * length;
    unsigned start, end, state, pos, loaded = 2;
    const uint4* words;
    uint4 ahead;

    __device__ __forceinline__ uint4 fetch(unsigned page) const {
        const unsigned i = page * 32 + lane;
        // A group may end inside the last vector. Both projection
        // boundaries are 16-byte aligned, including the end of down.
        return start + i * 16 < end ? words[i] : make_uint4(0, 0, 0, 0);
    }

    __device__ __forceinline__ void init(Page<GU, W>& page, const uint8_t* src, const unsigned* codes, int stride) {
        const unsigned group = (GU ? 0 : gu_groups) + blockIdx.x * warps + warp;
        const auto* offsets = reinterpret_cast<const unsigned*>(src + sizeof(Header));
        start = offsets[group];
        end = offsets[group + 1];
        // A scale directory entry covers sixteen rows. A 16-warp
        // down CTA processes two such entries, one per half CTA.
        const unsigned tile = GU ? blockIdx.x * W / 16 : gu_groups / 16 + blockIdx.x * W / 8;
        constexpr unsigned span = GU ? 1 : W / 8;
        const auto* dir = reinterpret_cast<const unsigned*>(src + directory);
        const unsigned lo = dir[tile], hi = dir[tile + span];

        // Warp prefix sum locates each state's high bits. A 16-byte
        // aligned fetch can start up to seven halfwords before the stream.
        state = reinterpret_cast<const uint16_t*>(src + start)[lane];
        const unsigned n = (src[start + 64 + lane/2] >> ((lane & 1) * 4)) & 15;
        unsigned total = n;
#pragma unroll
        for (int k = 1; k < 32; k *= 2) {
            unsigned x = __shfl_up_sync(full, total, k);
            if (lane >= k) total += x;
        }
        const unsigned bit = total - n;
        const auto* high = reinterpret_cast<const unsigned*>(src + start + state_bytes) + bit/32;
        const unsigned v = __funnelshift_r(high[0], high[1], bit & 31);
        state |= ((1u << n) | (v & ((1u << n) - 1))) << 16;
        start += state_bytes + 2 * ((__shfl_sync(full, total, 31) + 15) / 16);
        pos = (start & 15) / 2;
        start &= ~15u;
        words = reinterpret_cast<const uint4*>(src + start);
        page.ring[warp][lane] = fetch(0);
        page.ring[warp][32 + lane] = fetch(1);
        if constexpr (W == 16) {
            // Fused products share the table across 16 warps. Load four
            // entries at once and expand each flag byte in one store.
            auto* table = reinterpret_cast<uint4*>(page.table);
            for (unsigned j = threadIdx.x; j < 3 * 256; j += threads)
                table[j] = reinterpret_cast<const uint4*>(codes)[(j >> 8) * (stride / 4) + (j & 255)];
            for (unsigned j = threadIdx.x; j < length * warps / 4; j += threads) {
                const unsigned f = src[flags + base / 4 + j];
                reinterpret_cast<unsigned*>(page.scales)[j] =
                    (f | (f << 6) | (f << 12) | (f << 18)) & 0x03030303u;
            }
        } else {
            ahead = fetch(2);
            for (unsigned j = threadIdx.x; j < 3072; j += threads)
                page.table[j] = codes[(j >> 10) * stride + (j & 1023)];
            for (unsigned j = threadIdx.x; j < length * warps; j += threads)
                page.scales[j] = (src[flags + (base + j) / 4] >> (2 * (j & 3))) & 3;
        }
        __syncthreads();
        const unsigned bias = GU && W == 8 ? (blockIdx.x & 1) * W * length : 0;
        for (unsigned j = lo + 2 * threadIdx.x; j < hi; j += 2 * threads) {
            const unsigned p = *reinterpret_cast<const uint16_t*>(src + j);
            const unsigned offset = span == 2 && j >= dir[tile + 1] ? 8 * length : 0;
            const unsigned i = offset + (p >> 4) - bias;
            if (i < warps * length) page.scales[i] = 116 + (p & 15);
        }
        __syncthreads();
    }

    __device__ __forceinline__ uint2 next(Page<GU, W>& page, unsigned b, unsigned& exponent) {
        const unsigned f = page.scales[warp * length + b + lane / 2];
        const unsigned ctx = f < 3 ? f : 0;
        exponent = f < 3 ? 120 + (f == 1) : f;
        if (pos >= (loaded - 1) * 256) {
            __syncwarp();
            // Fused dots need the registers for accumulators. The
            // restore-only kernel still keeps a vector in flight.
            if constexpr (W == 16) {
                page.ring[warp][(loaded & 1) * 32 + lane] = fetch(loaded);
                ++loaded;
            } else {
                page.ring[warp][(loaded & 1) * 32 + lane] = ahead;
                ahead = fetch(++loaded);
            }
            __syncwarp();
        }
        const auto* queue = reinterpret_cast<const uint16_t*>(page.ring[warp]);
        const unsigned lower = (1u << lane) - 1;
        unsigned code[2]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= 6 && b == length - 16) {
                if (j == 6) code[1] |= state << 16;
                continue;
            }
            const unsigned info = page.table[ctx * 1024 + (state & 1023)];
            unsigned word = queue[(pos + lane) & 511];
            state = (state >> 10) * ((info >> 12) & 4095) + (info & 4095);
            const unsigned refill = __ballot_sync(full, state < seed);
            word = __shfl_sync(full, word, __popc(refill & lower));
            if (state < seed) state = __byte_perm(word, state, 0x5410);
            pos += __popc(refill);
            code[j/4] |= (info >> 24) << (8 * (j & 3));
        }
        return make_uint2(code[0], code[1]);
    }
};
} // namespace fastmx::row
