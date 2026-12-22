#include <cuda_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr) do { cudaError_t e_=(expr); if (e_ != cudaSuccess) { \
    std::fprintf(stderr,"line %d, %s: %s\n",__LINE__,#expr,cudaGetErrorString(e_)); \
    std::exit(1); } } while (0)
static int number(const char* s, int maximum) {
    int v=0;
    auto last=s+std::strlen(s);
    auto r=std::from_chars(s,last,v);
    if (r.ec!=std::errc{} || r.ptr!=last || v<1 || v>maximum) {
        std::fprintf(stderr,"expected integer 1..%d\n",maximum);
        std::exit(2);
    }
    return v;
}
// Every lane executes exactly 64 dependent or interleaved FFMA steps per
// loop. Lane-specific finite x values prevent uniform-register lowering.
template<int C>
__global__ void chains(float* dst, int loops, float factor, float step) {
    float x[C];
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    #pragma unroll
    for (int c=0;c<C;c++) x[c]=float((i&31)+c);
    #pragma unroll 1
    for (int j=0;j<loops;++j) {
        #pragma unroll
        for (int k=0;k<64;++k) {
            asm volatile("fma.rn.f32 %0,%0,%1,%2;" : "+f"(x[k%C]) : "f"(factor),"f"(step));
        }
    }
    #pragma unroll
    for (int c=0;c<C;c++) dst[c*gridDim.x*blockDim.x+i]=x[c];
}
template<int C>
void run(int blocks,int threads,int loops,int samples) {
    size_t n=size_t(blocks)*threads;
    std::vector<float> result(n*C);
    float* dst=nullptr;
    CHECK(cudaMalloc(&dst,n*C*sizeof(float)));
    cudaFuncAttributes attrs{};
    CHECK(cudaFuncGetAttributes(&attrs,chains<C>));
    int active=0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,chains<C>,threads,0));
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    for (int i=0;i<=samples;++i) {
        CHECK(cudaEventRecord(a));
        chains<C><<<blocks,threads>>>(dst,loops,1.0f,1.0f);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms=0;
        CHECK(cudaEventElapsedTime(&ms,a,b));
        if (i) std::printf("%d,%d,%d,%d,%d,%d,%d,%.9g\n",C,blocks,threads,loops,i,attrs.numRegs,active,ms);
    }
    CHECK(cudaMemcpy(result.data(),dst,n*C*sizeof(float),cudaMemcpyDeviceToHost));
    for (int c=0;c<C;++c) for (size_t i=0;i<n;++i) {
        float expected=float((i&31)+c+loops*(64/C));
        if (result[c*n+i]!=expected) {
            std::fprintf(stderr,"mismatch at %zu chain %d\n",i,c); std::exit(1);
        }
    }
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b)); CHECK(cudaFree(dst));
}
int main(int argc,char** argv) {
    if (argc!=6) {
        std::fprintf(stderr,"gpu-fma chains{1,2,4,8} blocks threads loops samples\n"); return 2;
    }
    int c=number(argv[1],8), blocks=number(argv[2],8192), threads=number(argv[3],1024);
    int loops=number(argv[4],131072), samples=number(argv[5],10000);
    if (threads%32 || (c & (c-1))) return 2;
    std::puts("chains,blocks,threads,loops,sample,registers,active_blocks_limit,event_ms");
    switch(c) {
#define CASE(N) case N: run<N>(blocks,threads,loops,samples); break
    CASE(1); CASE(2); CASE(4); CASE(8);
#undef CASE
    }
}
