#include <cuda_runtime.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Word = unsigned;
static_assert(sizeof(Word) == 4);
[[noreturn]] static void die(const char* msg) {
    std::fprintf(stderr,"%s\n",msg); std::exit(2);
}
#define CHECK(expr) do { cudaError_t e_=(expr); if (e_ != cudaSuccess) { \
    std::fprintf(stderr,"line %d, %s: %s\n",__LINE__,#expr,cudaGetErrorString(e_)); \
    std::exit(1); } } while (0)
static unsigned number(const std::string& str, unsigned low, unsigned high) {
    unsigned v{};
    auto end = str.data() + str.size();
    auto r = std::from_chars(str.data(), end, v);
    if (r.ec != std::errc{} || r.ptr != end || v < low || v > high) die("invalid numeric argument");
    return v;
}
__global__ void gather(Word* __restrict__ dst, const Word* __restrict__ src,
                       unsigned count, unsigned stride) {
    for (unsigned i=blockDim.x*blockIdx.x+threadIdx.x; i<count; i+=gridDim.x*blockDim.x)
        dst[i]=src[i*stride];
}
__global__ void walk(Word* dst, const Word* src, unsigned steps, unsigned start) {
    unsigned pos=start;
    for (unsigned i=0;i<steps;i++) pos=src[pos*32];
    *dst=pos;
}
__global__ void tick(Word* x) { ++*x; }

static void inventory(const cudaDeviceProp& p) {
    int driver=0, runtime=0, least=0, greatest=0;
    size_t freeB=0,totalB=0;
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CHECK(cudaMemGetInfo(&freeB,&totalB));
    char bus[32];
    CHECK(cudaDeviceGetPCIBusId(bus,sizeof(bus),0));
    std::printf("name=%s\npci=%s\nheaders=%d\ndriverApi=%d\nruntime=%d\npriorityLeast=%d\npriorityGreatest=%d\nfreeBytes=%zu\ntotalBytes=%zu\n",
                p.name,bus,CUDART_VERSION,driver,runtime,least,greatest,freeB,totalB);
#define SHOW(x) std::printf(#x "=%lld\n", (long long)p.x)
    SHOW(major); SHOW(minor); SHOW(multiProcessorCount); SHOW(warpSize);
    SHOW(maxThreadsPerBlock); SHOW(maxThreadsPerMultiProcessor); SHOW(maxBlocksPerMultiProcessor);
    SHOW(sharedMemPerBlock); SHOW(sharedMemPerBlockOptin); SHOW(sharedMemPerMultiprocessor);
    SHOW(reservedSharedMemPerBlock); SHOW(regsPerBlock); SHOW(regsPerMultiprocessor);
    SHOW(totalGlobalMem); SHOW(totalConstMem); SHOW(memoryBusWidth); SHOW(ECCEnabled);
    SHOW(l2CacheSize); SHOW(persistingL2CacheMaxSize); SHOW(accessPolicyMaxWindowSize);
    SHOW(clusterLaunch); SHOW(cooperativeLaunch); SHOW(concurrentKernels); SHOW(asyncEngineCount);
    SHOW(memoryPoolsSupported); SHOW(memoryPoolSupportedHandleTypes); SHOW(canMapHostMemory);
    SHOW(hostRegisterSupported); SHOW(hostNativeAtomicSupported); SHOW(unifiedAddressing);
    SHOW(managedMemory); SHOW(concurrentManagedAccess); SHOW(pageableMemoryAccess);
    SHOW(pageableMemoryAccessUsesHostPageTables); SHOW(directManagedMemAccessFromHost);
    SHOW(gpuDirectRDMASupported); SHOW(streamPrioritiesSupported);
#undef SHOW
    int blocks;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gather, 256, 0));
    std::printf("gather256BlocksPerSM=%d\n",blocks);
}
int main(int argc, char** argv) {
    if (argc<2) die("gpu info | gpu MODE bytes samples repeats [stride_words]");
    const std::string mode(argv[1]);
    bool h2d=mode=="h2d", d2h=mode=="d2h", both=mode=="duplex", d2d=mode=="d2d";
    bool page=mode=="pageable", wc=mode=="wc", mapped=mode=="mapped";
    bool scan=mode=="gather" || mapped, chase=mode=="chase", graph=mode=="graph";
    bool launch=mode=="launch" || graph;
    if (mode!="info" && !h2d && !d2h && !both && !d2d && !page && !wc && !scan && !chase && !launch)
        die("unknown mode");
    if (mode=="info" ? argc!=2 : (argc!=5 && !(scan && argc==6))) die("wrong argument count");
    unsigned bytes=0, samples=0, repeats=0, stride=1;
    if (mode!="info") {
        bytes=number(argv[2],4,1u<<30);
        samples=number(argv[3],1,100000);
        repeats=number(argv[4],1,10000);
        if (argc==6) stride=number(argv[5],1,4096);
        if (bytes%(4*stride) || (chase && bytes%128) || (launch && bytes!=4))
            die("size must divide into full strides, 128 B nodes for chase, exactly 4 B for launch/graph");
    }
    CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,0));
    if (mode=="info") { inventory(prop); return 0; }
    if (mapped && !prop.canMapHostMemory) die("mapped host memory unavailable");
    unsigned words=bytes/4, count=words/stride, nodes=bytes/128;
    unsigned grid=std::min((count+255)/256, unsigned(prop.multiProcessorCount)*16);
    std::vector<Word> pattern(words);
    std::mt19937 rng(12345);
    for (auto& x:pattern) x=rng();
    if (chase) {
        std::vector<Word> order(nodes);
        std::iota(order.begin(),order.end(),0u);
        std::shuffle(order.begin(),order.end(),rng);
        for (unsigned i=0; i<nodes; ++i) pattern[order[i]*32]=order[(i+1)%nodes];
    }
    cudaStream_t a,b;
    cudaEvent_t begin,end,joined;
    CHECK(cudaStreamCreateWithFlags(&a,cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&b,cudaStreamNonBlocking));
    CHECK(cudaEventCreate(&begin)); CHECK(cudaEventCreate(&end));
    CHECK(cudaEventCreateWithFlags(&joined,cudaEventDisableTiming));
    Word *in=nullptr,*out=nullptr,*up=nullptr,*down=nullptr;
    unsigned outWords=(launch||chase)?1:count;
    CHECK(cudaMalloc(&out,outWords*4));
    CHECK(cudaMemsetAsync(out,0,outWords*4,a));
    if (page) up=pattern.data();
    if (h2d || both || wc || mapped) {
        CHECK(cudaHostAlloc(&up,bytes,wc?cudaHostAllocWriteCombined:(mapped?cudaHostAllocMapped:cudaHostAllocDefault)));
        std::copy(pattern.begin(),pattern.end(),up);
    }
    if (d2h || both) CHECK(cudaMallocHost(&down,bytes));
    if (mapped) CHECK(cudaHostGetDevicePointer(&in,up,0));
    else if (chase || d2h || both || d2d || scan) {
        CHECK(cudaMalloc(&in,bytes));
        CHECK(cudaMemcpyAsync(in,pattern.data(),bytes,cudaMemcpyHostToDevice,a));
    }
    CHECK(cudaStreamSynchronize(a));
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    if (graph) {
        CHECK(cudaStreamBeginCapture(a,cudaStreamCaptureModeThreadLocal));
        for (unsigned j=0;j<repeats;++j) tick<<<1,1,0,a>>>(out);
        CHECK(cudaGetLastError());
        CHECK(cudaStreamEndCapture(a,&g));
        CHECK(cudaGraphInstantiate(&exec,g,0));
    }
    std::puts("mode,bytes,stride_words,sample,repeats,submit_ns,wall_ns,event_ms");
    for (unsigned i=0;i<=samples;++i) {
        auto t0=Clock::now();
        CHECK(cudaEventRecord(begin,a));
        if (both) CHECK(cudaStreamWaitEvent(b,begin,0));
        if (graph) CHECK(cudaGraphLaunch(exec,a));
        else for (unsigned j=0;j<repeats;++j) {
            if (both || h2d || wc || page) CHECK(cudaMemcpyAsync(out,up,bytes,cudaMemcpyHostToDevice,a));
            if (both || d2h) CHECK(cudaMemcpyAsync(down,in,bytes,cudaMemcpyDeviceToHost,both?b:a));
            if (d2d) CHECK(cudaMemcpyAsync(out,in,bytes,cudaMemcpyDeviceToDevice,a));
            if (scan) gather<<<grid,256,0,a>>>(out,in,count,stride);
            if (chase) walk<<<1,1,0,a>>>(out,in,nodes,i%nodes);
            if (launch) tick<<<1,1,0,a>>>(out);
        }
        CHECK(cudaGetLastError());
        if (both) {
            CHECK(cudaEventRecord(joined,b));
            CHECK(cudaStreamWaitEvent(a,joined,0));
        }
        CHECK(cudaEventRecord(end,a));
        auto t1=Clock::now();
        CHECK(cudaEventSynchronize(end));
        auto t2=Clock::now();
        float ms;
        CHECK(cudaEventElapsedTime(&ms,begin,end));
        auto ns=[](auto d){return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();};
        if (i) std::printf("%s,%u,%u,%u,%u,%lld,%lld,%.9g\n",argv[1],bytes,stride,i,repeats,ns(t1-t0),ns(t2-t0),ms);
    }
    if (down && !std::equal(pattern.begin(),pattern.end(),down)) die("D2H check failed");
    if (!d2h) {
        std::vector<Word> result(outWords);
        CHECK(cudaMemcpy(result.data(),out,outWords*4,cudaMemcpyDeviceToHost));
        for (unsigned j=0;j<outWords;++j) {
            Word expected=launch?(samples+1)*repeats:(chase?samples%nodes:pattern[j*stride]);
            if (result[j]!=expected) die("device result check failed");
        }
    }
    if (graph) { CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(g)); }
    if (in && !mapped) CHECK(cudaFree(in));
    CHECK(cudaFree(out));
    if (up && !page) CHECK(cudaFreeHost(up));
    if (down) CHECK(cudaFreeHost(down));
    CHECK(cudaEventDestroy(begin)); CHECK(cudaEventDestroy(end)); CHECK(cudaEventDestroy(joined));
    CHECK(cudaStreamDestroy(a)); CHECK(cudaStreamDestroy(b));
}
