#pragma once
#include "timing.hpp"
#include <cuda_runtime_api.h>
namespace qtest {
// Record events in existing streams. Read back only completed pairs without
// a synchronization. A tail pair can still be outstanding when serving stops.
struct Events {
    struct Pair {
        cudaEvent_t a{}, b{};
        int layer, count;
    };
    Pair ring[64]{};
    int head = 0, tail = 0;
    char tag;
    explicit Events(char id) : tag(id) {}
    void flush() {
        if (!timed()) return;
        while (head < tail) {
            auto& p = ring[head % 64];
            auto status = cudaEventQuery(p.b);
            if (status == cudaErrorNotReady) return;
            float ms = 0;
            if (status != cudaSuccess || cudaEventElapsedTime(&ms, p.a, p.b) != cudaSuccess) std::abort();
            std::fprintf(log_file(), "%c,%d,%d,%d,%.8f\n", tag, head++, p.layer, p.count, ms);
        }
    }
    void start(cudaStream_t s, int layer, int count) {
        if (!timed()) return;
        flush();
        if (tail - head == 64) std::abort();
        auto& p = ring[tail % 64];
        if (!p.a && (cudaEventCreate(&p.a) != cudaSuccess || cudaEventCreate(&p.b) != cudaSuccess)) std::abort();
        p.layer = layer;
        p.count = count;
        if (cudaEventRecord(p.a, s) != cudaSuccess) std::abort();
    }
    void end(cudaStream_t s) {
        if (timed() && cudaEventRecord(ring[(tail++) % 64].b, s) != cudaSuccess) std::abort();
    }
};
inline Events share('G'), wait_word('W'), h2d('H'), prefill_compute('K');
} // namespace qtest
