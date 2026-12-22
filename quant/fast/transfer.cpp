// G4 host-to-device probe. Synthetic bytes only. Compile using g++ and libcudart.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr size_t GiB = 1ull << 30;
constexpr int slots = 32, max_batch = 6;
static double us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
static void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
static size_t available() {
    std::ifstream in("/proc/meminfo");
    std::string key, rest;
    size_t kb;
    while (in >> key >> kb) {
        if (key == "MemAvailable:") return kb * 1024;
        std::getline(in, rest);
    }
    throw std::runtime_error("missing MemAvailable");
}
struct Mapping {
    size_t size;
    uint8_t* ptr;
    explicit Mapping(size_t n) : size(n), ptr(static_cast<uint8_t*>(
        mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0))) {
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap");
        madvise(ptr, n, MADV_HUGEPAGE);
    }
    Mapping(const Mapping&) = delete;
    ~Mapping() { munmap(ptr, size); }
};

static void verify(uint8_t* device, const uint8_t* src, size_t n) {
    std::vector<uint8_t> actual(n);
    check(cudaMemcpy(actual.data(), device, n, cudaMemcpyDeviceToHost));
    if (std::memcmp(src, actual.data(), n)) throw std::runtime_error("H2D differs from host");
}

// Run separately from the transfer matrix. Touch each page, register one
// contiguous range and verify DMA at both ends and the middle before reuse.
static void probe(size_t gib) {
    if (!gib || gib > 95) throw std::invalid_argument("expected 1..95 GiB");
    size_t n = gib * GiB;
    size_t before = available();
    if (before < n + 24 * GiB) throw std::runtime_error("probe needs 24 GiB free beyond requested range");
    Mapping m(n);
    auto start = Clock::now();
#pragma omp parallel for num_threads(16) schedule(static)
    for (size_t j = 0; j < n; j += 4096) m.ptr[j] = uint8_t((j >> 12) * 157 + (j >> 21) + (j >> 30));
    double touch = us(start);
    start = Clock::now();
    auto err = cudaHostRegister(m.ptr, n, cudaHostRegisterDefault);
    double pin = us(start);
    if (err != cudaSuccess) {
        std::printf("{\"type\":\"pin\",\"gib\":%zu,\"result\":\"%s\",\"pin_ms\":%.3f}\n",
                    gib, cudaGetErrorName(err), pin / 1000);
        throw std::runtime_error(cudaGetErrorString(err));
    }
    auto after = available();
    uint8_t* d;
    check(cudaMalloc(reinterpret_cast<void**>(&d), 4096));
    for (size_t pos : {size_t(0), n / 2, n - 4096}) {
        check(cudaMemcpy(d, m.ptr + pos, 4096, cudaMemcpyHostToDevice));
        verify(d, m.ptr + pos, 4096);
    }
    check(cudaFree(d));
    start = Clock::now();
    check(cudaHostUnregister(m.ptr));
    double unpin = us(start);
    std::printf("{\"type\":\"pin\",\"gib\":%zu,\"result\":\"ok\",\"verified_pages\":3,"
                "\"touch_ms\":%.3f,\"pin_ms\":%.3f,\"unpin_ms\":%.3f,\"before_gib\":%.3f,\"during_gib\":%.3f}\n",
                gib, touch / 1000, pin / 1000, unpin / 1000, double(before) / GiB, double(after) / GiB);
}

struct Traffic {
    static constexpr size_t span = 32 << 20;
    std::atomic<bool> stop{false};
    std::atomic<int> ready{0};
    std::atomic<uint64_t> bytes{0};
    std::vector<std::jthread> pool;
    explicit Traffic(int count) {
        for (int i = 0; i < count; ++i) {
            pool.emplace_back([this, i](std::stop_token token) {
                Mapping m(span);
                std::memset(m.ptr, 1 + i, span);
                ++ready;
                while (!token.stop_requested() && !stop.load(std::memory_order_relaxed)) {
                    for (size_t j = 0; j < span; j += 64) {
                        auto v = _mm512_load_si512(m.ptr + j);
                        asm volatile("" : : "v"(v) : "memory");
                    }
                    bytes.fetch_add(span, std::memory_order_relaxed);
                }
            });
        }
        while (ready.load() < count) std::this_thread::yield();
    }
    ~Traffic() { stop = true; }
};

struct Source {
    uint8_t* base;
    uint8_t* stage;
    const char* name;
};
struct Sample { double submit, complete; };
struct Transfer {
    size_t bytes, stride;
    uint8_t* device;
    cudaStream_t stream;
    Transfer(size_t n, size_t pitch) : bytes(n), stride(pitch) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMalloc(reinterpret_cast<void**>(&device), max_batch * stride));
    }
    ~Transfer() { cudaStreamDestroy(stream); cudaFree(device); }
    // A coprime stride gives 32 different cold reads before reuse.
    int id(int step, int j) const { return (13 * (step + j)) % slots; }
    Sample copy(Source src, int n, int step, bool verify_copy) {
        auto start = Clock::now();
        for (int j = 0; j < n; ++j) {
            auto* p = src.base + id(step, j) * bytes;
            if (src.stage) {
                auto* buf = src.stage + j * stride;
                std::memcpy(buf, p, bytes);
                p = buf;
            }
            check(cudaMemcpyAsync(device + j * stride, p, bytes, cudaMemcpyHostToDevice, stream));
        }
        double submit = us(start);
        check(cudaStreamSynchronize(stream));
        double elapsed = us(start);
        if (verify_copy)
            for (int j = 0; j < n; ++j)
                verify(device + j * stride, src.base + id(step, j) * bytes, bytes);
        return {submit, elapsed};
    }
};

static void measure(const Source (&src)[3], Transfer& transfer, int reps, int readers) {
    Traffic pressure(readers);
    for (int n = 1; n <= max_batch; ++n) {
        std::vector<double> submit[3], wall[3];
        for (int j = 0; j < 3; ++j) transfer.copy(src[j], n, j * 7, true);
        auto previous = pressure.bytes.load();
        auto start = Clock::now();
        for (int r = 0; r < reps + 4; ++r) {
            for (int j = 0; j < 3; ++j) {
                // Both directions rotate to balance ordering effects.
                int m = (r + (r % 2 ? 2 - j : j)) % 3;
                auto s = transfer.copy(src[m], n, n * r, false);
                if (r >= 4) {
                    submit[m].push_back(s.submit);
                    wall[m].push_back(s.complete);
                }
            }
        }
        double secs = us(start) / 1e6;
        double read = double(pressure.bytes.load() - previous) / 1e9 / secs;
        for (int m = 0; m < 3; ++m) {
            transfer.copy(src[m], n, 31 - m * 7, true);
            auto& w = wall[m];
            auto& t = submit[m];
            std::sort(w.begin(), w.end());
            std::sort(t.begin(), t.end());
            int mid = (reps - 1) / 2, tail = (reps * 95 + 99) / 100 - 1;
            std::printf("{\"type\":\"copy\",\"path\":\"%s\",\"readers\":%d,\"read_GB_s\":%.2f,"
                        "\"count\":%d,\"bytes_each\":%zu,\"stride\":%zu,\"reps\":%d,\"submit_p50_us\":%.3f,"
                        "\"submit_p95_us\":%.3f,\"p50_us\":%.3f,\"p95_us\":%.3f,\"GB_s\":%.3f,\"verified_batches\":2}\n",
                        src[m].name, readers, read, n, transfer.bytes, transfer.stride, reps, t[mid], t[tail],
                        w[mid], w[tail], n * transfer.bytes / w[mid] / 1000);
        }
    }
}

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    int reps = 49, readers = 23;
    size_t bytes = 16766464, stride = 20409856;
    std::string sizes;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (++i >= argc) throw std::invalid_argument("missing value");
        if (arg == "--reps") reps = std::stoi(argv[i]);
        else if (arg == "--readers") readers = std::stoi(argv[i]);
        else if (arg == "--bytes") bytes = std::stoull(argv[i]);
        else if (arg == "--stride") stride = std::stoull(argv[i]);
        else if (arg == "--pin-gib") sizes = argv[i];
        else throw std::invalid_argument("unknown option");
    }
    if (!bytes || bytes % 16 || stride < bytes || stride % 16 || stride > (32u << 20) ||
        reps < 1 || reps > 256 || readers < 0 || readers > 48)
        throw std::invalid_argument("invalid benchmark shape");
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    int driver;
    cudaDeviceProp gpu{};
    check(cudaDriverGetVersion(&driver));
    check(cudaGetDeviceProperties(&gpu, 0));
    rlimit limit{};
    if (getrlimit(RLIMIT_MEMLOCK, &limit)) throw std::runtime_error("getrlimit");
    std::printf("{\"type\":\"gpu\",\"name\":\"%s\",\"driver\":%d,\"memlock_bytes\":%llu}\n",
                gpu.name, driver, static_cast<unsigned long long>(limit.rlim_cur));
    if (!sizes.empty()) {
        std::istringstream input(sizes);
        std::string value;
        while (std::getline(input, value, ',')) probe(std::stoull(value));
        return 0;
    }
    size_t ring = slots * bytes, staging = max_batch * stride;
    if (available() < 3 * ring + staging + readers * Traffic::span + 4 * GiB)
        throw std::runtime_error("insufficient free memory for isolated transfer probe");
    Mapping registered(ring), pageable(ring);
    uint8_t *allocated, *stage;
    auto start = Clock::now();
    check(cudaHostAlloc(reinterpret_cast<void**>(&allocated), ring, cudaHostAllocDefault));
    double alloc = us(start);
    check(cudaHostAlloc(reinterpret_cast<void**>(&stage), staging, cudaHostAllocDefault));
    // Initialize every byte with a deterministic pattern. Include the block
    // and source identifiers so stale destinations and permutations fail.
#pragma omp parallel for num_threads(16) schedule(static)
    for (size_t i = 0; i < ring; ++i) {
        uint8_t v = uint8_t(i * 83 + (i >> 11) + (i >> 20) + (i >> 24) * 7);
        registered.ptr[i] = allocated[i] = pageable.ptr[i] = v;
    }
    start = Clock::now();
    check(cudaHostRegister(registered.ptr, ring, cudaHostRegisterDefault));
    double reg = us(start);
    std::printf("{\"type\":\"setup\",\"ring_bytes\":%zu,\"register_ms\":%.3f,\"alloc_ms\":%.3f}\n",
                ring, reg / 1000, alloc / 1000);
    Source source[] = {{registered.ptr, nullptr, "register"}, {allocated, nullptr, "alloc"},
                       {pageable.ptr, stage, "staged"}};
    Transfer transfer(bytes, stride);
    measure(source, transfer, reps, 0);
    if (readers) measure(source, transfer, reps, readers);
    check(cudaHostUnregister(registered.ptr));
    check(cudaFreeHost(stage));
    check(cudaFreeHost(allocated));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "transfer: %s\n", e.what());
    return 1;
}
