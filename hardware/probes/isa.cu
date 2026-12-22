// Disassembly inputs only. One complete warp, replicated fragments.
// Operand values are opaque, output stays live. No performance inference.
#include <cuda_runtime.h>
extern "C" __global__ void dot4(int* d, unsigned a, unsigned b, int c) {
    int r,s;
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
                 "{%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=r"(r),"=r"(s) : "r"(a),"r"(b),"r"(c));
    d[threadIdx.x*2]=r; d[threadIdx.x*2+1]=s;
}
extern "C" __global__ void dot8(int* d, unsigned a, unsigned b, int c) {
    int r,s;
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=r"(r),"=r"(s) : "r"(a),"r"(b),"r"(c));
    d[threadIdx.x*2]=r; d[threadIdx.x*2+1]=s;
}
extern "C" __global__ void bits(int* d, unsigned a, unsigned b, int c) {
    int r,s;
    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
                 "{%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=r"(r),"=r"(s) : "r"(a),"r"(b),"r"(c));
    d[threadIdx.x*2]=r; d[threadIdx.x*2+1]=s;
}
extern "C" __global__ void fp64(double* d, double a, double b, double c) {
    double r,s;
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                 "{%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=d"(r),"=d"(s) : "d"(a),"d"(b),"d"(c));
    d[threadIdx.x*2]=r; d[threadIdx.x*2+1]=s;
}
extern "C" __global__ void pair(unsigned long long* d, unsigned long long a,
                              unsigned long long b, unsigned long long c) {
    unsigned long long r;
    asm volatile("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(r) : "l"(a),"l"(b),"l"(c));
    d[threadIdx.x]=r;
}
extern "C" __global__ void varying(unsigned long long* d, const unsigned long long* x) {
    unsigned i=threadIdx.x;
    unsigned long long r;
    asm volatile("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(r) : "l"(x[i]),"l"(x[i+32]),"l"(x[i+64]));
    d[i]=r;
}
