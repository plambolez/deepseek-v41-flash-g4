// Diagnostic build only. One foreground GPU and one submitter. Record
// on the original streams, read back after a whole window or chunk.
#pragma once
#ifndef BASALT_FMX1_PROFILE
namespace mxtrace {
struct Span {
    template <class... Args> explicit Span(Args...) {}
    void end() {}
};
using Host = Span;
using Pass = Span;
inline void layer(int) {}
}
#else
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace mxtrace {
using Clock = std::chrono::steady_clock;
inline void check(cudaError_t r) {
    if (r != cudaSuccess) {
        std::fprintf(stderr, "trace: %s\n", cudaGetErrorString(r));
        std::abort();
    }
}

struct Sample {
    cudaEvent_t a{}, b{};
    const char* name{};
    int layer = -1;
    size_t bytes = 0;
    bool gpu = false;
    Clock::time_point start{};
    double host = 0;
};

struct Recorder {
    FILE* file = nullptr;
    std::vector<Sample> pool;
    int seq = 0, layer = -1, count = 0;
    bool active = false;
    Recorder() {
        const auto* path = std::getenv("FASTMX_PROFILE");
        if (!path) return;
        file = std::fopen(path, "wx");
        if (!file) std::abort();
        std::fputs("seq,phase,pos,rows,layer,op,start_us,end_us,host_us,bytes\n", file);
        // Capacity for two-stage prefill, incl. compact and cold copies,
        // restore + patch, staging waits and native products.
        pool.resize(65536);
        for (auto& s : pool) {
            check(cudaEventCreate(&s.a));
            check(cudaEventCreate(&s.b));
        }
    }
    ~Recorder() {
        if (file) std::fclose(file);
        for (auto& s : pool) {
            cudaEventDestroy(s.a);
            cudaEventDestroy(s.b);
        }
    }
};
inline Recorder& rec() { static Recorder r; return r; }

inline void layer(int index) { rec().layer = index; }

struct Span {
    Sample* item = nullptr;
    cudaStream_t stream{};
    Span(const char* name, void* st, size_t bytes = 0, bool gpu = true) {
        auto& r = rec();
        if (!r.active) return;
        auto& s = r.pool.at(r.count++);
        item = &s;
        stream = static_cast<cudaStream_t>(st);
        s.layer = r.layer;
        s.name = name;
        s.bytes = bytes;
        s.gpu = gpu;
        if (gpu) check(cudaEventRecord(s.a, stream));
        s.start = Clock::now();
    }
    void end() {
        if (!item) return;
        item->host = std::chrono::duration<double, std::micro>(Clock::now() - item->start).count();
        if (item->gpu) check(cudaEventRecord(item->b, stream));
        item = nullptr;
    }
    ~Span() { end(); }
};
struct Host : Span {
    explicit Host(const char* name) : Span(name, nullptr, 0, false) {}
};

struct Pass {
    char phase;
    int rows;
    int64_t pos;
    cudaStream_t stream;
    Pass(char kind, int n, int64_t p, void* st)
        : phase(kind), rows(n), pos(p), stream(static_cast<cudaStream_t>(st)) {
        auto& r = rec();
        r.layer = -1;
        r.count = 0;
        r.active = r.file && (kind == 'p' ? n >= 512 : kind == 'd' && n >= 1 && n <= 8);
        if (r.active) {
            ++r.seq;
            check(cudaEventRecord(r.pool.back().a, stream));
        }
    }
    ~Pass() {
        auto& r = rec();
        if (!r.active) return;
        r.active = false;
        // The original implementation already synchronizes its compute
        // stream. Other streams can still be completing an eviction.
        auto anchor = r.pool.back().a;
        if (size_t(r.count) >= r.pool.size()) std::abort();
        auto us = [anchor](cudaEvent_t ev) {
            float ms = 0;
            check(cudaEventElapsedTime(&ms, anchor, ev));
            return ms * 1000.;
        };
        for (int i = 0; i < r.count; ++i) {
            auto& s = r.pool[i];
            if (s.gpu) check(cudaEventSynchronize(s.b));
            std::fprintf(r.file, "%d,%c,%lld,%d,%d,%s,%.3f,%.3f,%.3f,%zu\n",
                         r.seq, phase, (long long)pos, rows, s.layer, s.name, s.gpu ? us(s.a) : 0.,
                         s.gpu ? us(s.b) : 0., s.host, s.bytes);
        }
        std::fflush(r.file);
    }
};
} // namespace mxtrace
#endif
