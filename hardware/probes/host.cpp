#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

using Clock = std::chrono::steady_clock;
[[noreturn]] static void fail(const char* msg) {
    std::fprintf(stderr, "%s\n", msg);
    std::exit(2);
}
static unsigned number(const std::string& str, unsigned low, unsigned high) {
    unsigned v{};
    auto end = str.data() + str.size();
    auto r = std::from_chars(str.data(), end, v);
    if (r.ec != std::errc{} || r.ptr != end || v < low || v > high) fail("invalid numeric argument");
    return v;
}
struct Gate {
    std::mutex lock;
    std::condition_variable cv;
    unsigned arrived = 0, generation = 0;
    void wait(unsigned count) {
        std::unique_lock<std::mutex> guard(lock);
        auto g = generation;
        if (++arrived == count) {
            arrived = 0;
            ++generation;
            cv.notify_all();
        } else cv.wait(guard, [&]{ return generation != g; });
    }
};
struct alignas(128) Record {
    Clock::time_point begin, end;
    uint64_t value;
};
[[gnu::noinline]] static uint64_t read_words(const uint64_t* p, size_t words) {
    uint64_t sum = 0;
    for (size_t i = 0; i < words; ++i) sum += p[i];
    return sum;
}
[[gnu::noinline]] static uint64_t chase(const uint64_t* p, size_t lines, uint64_t i) {
    for (size_t k = 0; k < lines; ++k) i = p[i * 8];
    return i;
}
int main(int argc, char** argv) {
    if (argc < 5 || argc > 6) fail("host read|chase KiB_per_worker workers samples [cpu0,cpu1,...]");
    const std::string mode(argv[1]);
    if (mode != "read" && mode != "chase") fail("expected read or chase");
    size_t bytes = size_t(number(argv[2], 1, 16u << 20)) * 1024;
    unsigned workers = number(argv[3], 1, 256), samples = number(argv[4], 1, 100000);
    if (bytes * workers > (size_t(32) << 30)) fail("reduce total working set to <= 32 GiB");
    std::vector<unsigned> cpus;
    if (argc == 6) {
#ifdef __linux__
        std::string s(argv[5]);
        for (;;) {
            auto pos = s.find(',');
            auto cpu = number(s.substr(0, pos), 0, CPU_SETSIZE-1);
            if (std::find(cpus.begin(), cpus.end(), cpu) != cpus.end()) fail("duplicate CPU");
            cpus.push_back(cpu);
            if (pos == s.npos) break;
            s.erase(0, pos+1);
        }
        if (cpus.size() != workers) fail("supply exactly one CPU per worker");
#else
        fail("affinity requires Linux");
#endif
    }
    Gate gate;
    std::vector<Record> rec(workers);
    std::vector<std::thread> team;
    std::puts("mode,workers,bytes_per_worker,sample,span_ns,slowest_ns,start_skew_ns,checksum");
    for (unsigned w=0; w<workers; ++w) team.emplace_back([&,w] {
#ifdef __linux__
        if (!cpus.empty()) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpus[w], &mask);
            if (sched_setaffinity(0, sizeof(mask), &mask)) { std::perror("sched_setaffinity"); std::exit(2); }
        }
#endif
        size_t words=bytes/8, lines=bytes/64;
        std::unique_ptr<uint64_t[]> data(new uint64_t[words]);
        std::mt19937_64 rng(12345+w);
        uint64_t expected=0;
        if (mode=="chase") {
            std::vector<uint32_t> order(lines);
            std::iota(order.begin(), order.end(), 0u);
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t i=0; i<lines; ++i) data[size_t(order[i])*8] = order[(i+1)%lines];
        } else {
            for (size_t i=0; i<words; ++i) expected += (data[i]=rng());
        }
        auto ns=[](auto d){return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();};
        for (unsigned j=0; j<=samples; ++j) {
            gate.wait(workers);
            auto& out=rec[w];
            uint64_t start=j%lines;
            bool serial=mode=="chase";
            asm volatile("" ::: "memory");
            out.begin=Clock::now();
            out.value = serial ? chase(data.get(), lines, start) : read_words(data.get(), words);
            out.end=Clock::now();
            asm volatile("" ::: "memory");
            if (out.value != (serial ? start : expected)) fail("checksum mismatch");
            gate.wait(workers);
            if (w==0 && j) {
                auto first=out.begin, last=first, finish=out.end;
                int64_t slow=0;
                uint64_t sum=0;
                for (auto& r : rec) {
                    first=std::min(first,r.begin); last=std::max(last,r.begin);
                    finish=std::max(finish,r.end); slow=std::max<int64_t>(slow,ns(r.end-r.begin)); sum+=r.value;
                }
                std::printf("%s,%u,%zu,%u,%lld,%lld,%lld,%llu\n",mode.c_str(),workers,bytes,j,
                    (long long)ns(finish-first),(long long)slow,(long long)ns(last-first),(unsigned long long)sum);
            }
        }
    });
    for (auto& t:team) t.join();
}
