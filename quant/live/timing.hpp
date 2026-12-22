#pragma once
// Private guest measurements. D/P timestamps and worker totals are in ns.
// Workers accumulate separately. Read/reset after the normal layer join.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <sched.h>
namespace qtest {
using Tick = long long;
inline Tick now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
inline bool timed() {
    static const bool enabled = std::getenv("MX_TIMING");
    return enabled;
}
inline FILE* log_file() {
    static FILE* out = std::fopen(std::getenv("MX_TIMING"), "wx");
    if (!out) std::abort();
    return out;
}
struct alignas(128) Slot {
    Tick total[2]{}, unpack[2]{}, jobs[2]{}, groups[2]{};
    uint64_t cpus = 0;
};
inline Slot slots[128];
inline std::atomic<int> next_slot{0};
inline Slot& mine() {
    static thread_local int id = next_slot.fetch_add(1);
    if (id >= 128) std::abort();
    return slots[id];
}
struct Task {
    int m;
    Tick t;
    explicit Task(int role) : m(role), t(timed() ? now() : 0) {}
    ~Task() {
        if (!t) return;
        auto& a = mine();
        a.total[m] += now() - t;
        a.jobs[m]++;
        a.cpus |= uint64_t(1) << (sched_getcpu() & 63);
    }
};
inline void time_group(int m, Tick start) {
    auto& a = mine();
    a.unpack[m] += now() - start;
    a.groups[m]++;
}
inline void record(int layer, int count, Tick a, Tick b, Tick c, Tick d, Tick e, Tick f, Tick g, Tick h) {
    if (!timed()) return;
    Slot sum{};
    int active = 0;
    Tick max_worker = 0;
    for (int i = 0; i < next_slot; ++i) {
        auto& v = slots[i];
        if (!v.cpus) continue;
        ++active;
        Tick t = v.total[0] + v.total[1];
        if (t > max_worker) max_worker = t;
        sum.cpus |= v.cpus;
        for (int m = 0; m < 2; ++m) {
            sum.total[m] += v.total[m];
            sum.unpack[m] += v.unpack[m];
            sum.jobs[m] += v.jobs[m];
            sum.groups[m] += v.groups[m];
        }
        v = {};
    }
    std::fprintf(
        log_file(),
        "D,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%d,%lld,%llu\n",
        layer, count, a, b, c, d, e, f, g, h, sum.total[0], sum.total[1], sum.unpack[0], sum.unpack[1], sum.jobs[0],
        sum.jobs[1], sum.groups[0], sum.groups[1], active, max_worker, (unsigned long long)sum.cpus);
    if (layer == 39) std::fflush(log_file());
}
} // namespace qtest
