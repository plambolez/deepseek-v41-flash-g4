// One warp, one 16x8x64 E2M1 tile, two UE8M0 scales per row or column.
// Compile as ordinary C++ to test the packer, with nvcc to also test the GPU.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e_)); \
    std::exit(1); } } while (0)
#endif

struct Lane {
    uint32_t a[4], b[2], sa, sb;
    float c[4];
};
struct Result { float d[4]; };

#ifdef __CUDACC__
__global__ void dot(const Lane* inputs, Result* outputs) {
    const Lane& x = inputs[threadIdx.x];
    float d0 = x.c[0], d1 = x.c[1], d2 = x.c[2], d3 = x.c[3];
    constexpr uint16_t zero = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X."
        "f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%12,%12}, {%11}, {%12,%12};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(x.a[0]), "r"(x.a[1]), "r"(x.a[2]), "r"(x.a[3]),
          "r"(x.b[0]), "r"(x.b[1]), "r"(x.sa), "r"(x.sb), "h"(zero));
    outputs[threadIdx.x] = Result{{d0, d1, d2, d3}};
}
#endif

// All products and partial sums fit exactly. Nonuniform data catches
// scale swaps that a matrix of ones with unit scales would miss.
static int val(unsigned code) {
    constexpr int mag[4] = {0, 1, 2, 4};
    return (code & 8 ? -1 : 1) * mag[(code >> 1) & 3];
}
static unsigned nibble(int row, int k, int seed) {
    uint32_t u = (seed * 65537u + row * 64u + k) * 2654435761u;
    u ^= u >> 17;
    u *= 2246822519u;
    return (u >> 28) & 14;
}
static unsigned scale(int row, int h, int seed) {
    return 127 + ((row * (h + 1) + seed + h) % 4);
}
static int value(int row, int k, int seed) {
    return val(nibble(row, k, seed)) * (1 << (scale(row, k / 32, seed) - 127));
}

int main() {
    Lane in[32]{};
    Result out[32]{};
    int a[16][64]{}, b[8][64]{};
    constexpr int sa = 17, sb = 42;
    for (int l = 0; l < 32; ++l) {
        const int g = l / 4, t = l % 4;
        for (int h = 0; h < 2; ++h) {
            in[l].sa |= scale(g + 8 * (t % 2), h, sa) << (8 * h);
            in[l].sb |= scale(g, h, sb) << (8 * h);
            for (int i = 0; i < 8; ++i) {
                int k = h * 32 + t * 8 + i;
                in[l].b[h] |= nibble(g, k, sb) << (4 * i);
                for (int r = 0; r < 2; ++r)
                    in[l].a[h * 2 + r] |= nibble(g + 8 * r, k, sa) << (4 * i);
            }
        }
        for (int i = 0; i < 4; ++i) in[l].c[i] = float(l * 4 + i);
    }
    // Invert the fragment map from matrix coordinates. Only the low
    // pair of A scale lanes and the first B scale lane are selected.
    for (int k = 0; k < 64; ++k) {
        int h = k / 32, t = (k / 8) % 4, s = 4 * (k % 8);
        for (int r = 0; r < 16; ++r) {
            int base = (r % 8) * 4;
            int exp = int((in[base + r / 8].sa >> (h * 8)) & 255) - 127;
            if (exp < 0 || exp > 3) return 1;
            a[r][k] = val(in[base + t].a[h * 2 + r / 8] >> s) * (1 << exp);
            if (a[r][k] != value(r, k, sa)) return 1;
        }
        for (int n = 0; n < 8; ++n) {
            int exp = int((in[n * 4].sb >> (h * 8)) & 255) - 127;
            if (exp < 0 || exp > 3) return 1;
            b[n][k] = val(in[n * 4 + t].b[h] >> s) * (1 << exp);
            if (b[n][k] != value(n, k, sb)) return 1;
        }
    }
#ifdef __CUDACC__
    Lane* device_in = nullptr;
    Result* device_out = nullptr;
    CHECK(cudaMalloc(&device_in, sizeof(in)));
    CHECK(cudaMalloc(&device_out, sizeof(out)));
    CHECK(cudaMemcpy(device_in, in, sizeof(in), cudaMemcpyHostToDevice));
    dot<<<1, 32>>>(device_in, device_out);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(device_in));
    CHECK(cudaFree(device_out));
#else
    for (int r = 0; r < 16; ++r) for (int n = 0; n < 8; ++n) {
        int l = (r % 8) * 4 + n / 2, i = (r / 8) * 2 + n % 2;
        float z = in[l].c[i];
        for (int k = 0; k < 64; ++k) z += a[r][k] * b[n][k];
        out[l].d[i] = z;
    }
#endif
    for (int l = 0; l < 32; ++l) for (int i = 0; i < 4; ++i) {
        int r = l / 4 + 8 * (i / 2), n = (l % 4) * 2 + i % 2;
        int expected = l * 4 + i;
        for (int k = 0; k < 64; ++k) expected += value(r, k, sa) * value(n, k, sb);
        if (out[l].d[i] != float(expected)) {
            std::fprintf(stderr, "D[%d,%d] got %g expected %d\n", r, n, out[l].d[i], expected);
            return 1;
        }
    }
#ifdef __CUDACC__
    std::puts("PASS CUDA MXFP4 16x8x64, 128 outputs");
#else
    std::puts("PASS host fragment round trip and dot products only, 128 outputs");
#endif
}
