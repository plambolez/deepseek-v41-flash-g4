#include "fmx_read.hpp"
#include <cassert>
#include <sstream>

using namespace fmx_read;

// Exercise two neighboring partitions, a spare, an oversized expert that
// shifts page alignment and a final compact slot across the pin budget.
void check_pin_plan() {
    constexpr size_t stride = 6144, split = 40960;
    alignas(4096) uint8_t ram[split + 4 * stride]{};
    std::vector<Job> jobs{
        {0, 0, 0, 7000, ram + stride},
        {1, 0, 0, 5000, ram + split},
        {2, 0, 0, 5120, ram + stride + 7000},
        {3, 0, 0, 5500, ram + split + stride},
        {4, 0, 0, 5200, ram + 2 * stride + 7000},
        {5, 0, 0, 6000, ram + split + 2 * stride},
        {6, 0, 0, 6100, ram + 3 * stride + 7000},
        {7, 0, 0, 5300, ram + split + 3 * stride},
        {8, 0, 0, 5300, ram + 4 * stride + 7000},
    };
    auto original = jobs;
    PinPlan plan;
    plan.append(jobs, ram + split, 4 * stride, stride, 0, 2 * stride);
    plan.append(jobs, ram, 28672, stride, stride, 2 * stride);
    assert(plan.ranges.size() == 4);
    assert(plan.ranges[0].base == ram + split && plan.ranges[1].base == ram + split + 2 * stride);
    assert(plan.ranges[2].base == ram && plan.ranges[3].base == ram + 2 * stride);
    assert(plan.ranges[3].base + plan.ranges[3].bytes == ram + 28672);
    assert(jobs[2].dst == ram + stride && jobs[0].dst == ram + 3 * stride);
    for (const auto& j : jobs) {
        assert(j.bytes == original[j.id].bytes);
        auto* end = j.dst + std::max(j.bytes, stride);
        assert(j.dst >= ram + stride && end <= ram + sizeof(ram));
        if (j.id == 6 || j.id == 8) {
            assert(j.dst == original[j.id].dst && j.batch == SIZE_MAX);
        } else {
            const auto& r = plan.ranges.at(j.batch - 1);
            assert(uintptr_t(r.base) % 4096 == 0 && j.dst >= r.base && end <= r.base + r.bytes);
        }
        for (const auto& k : jobs)
            assert(j.id == k.id || end <= k.dst || j.dst >= k.dst + std::max(k.bytes, stride));
    }

    std::atomic<size_t> ready{0};
    Direct direct{&ready};
    std::thread reader([&] {
        for (auto i : {1, 5, 2, 0, 6, 8}) {
            assert(direct.target(jobs[i]) == jobs[i].dst);
            assert(ready.load() >= jobs[i].batch);
        }
    });
    for (size_t n = 1; n <= plan.ranges.size(); ++n) {
        ready.store(n);
        ready.notify_all();
    }
    ready.store(SIZE_MAX);
    ready.notify_all();
    reader.join();
}

// Model an asynchronous device copy that only becomes visible at wait().
// Overwriting a live slot or publishing before the final wait fails the test.
struct Deferred {
    uint8_t bytes[64]{};
    const Job* pending = nullptr;
    void wait() {
        if (pending) std::memcpy(pending->dst, bytes, pending->bytes);
        pending = nullptr;
    }
    uint8_t* target(const Job& j) {
        assert(!pending && j.bytes <= sizeof(bytes));
        return bytes;
    }
    void submit(const Job& j) { pending = &j; }
};

int main(int argc, char** argv) {
    assert(argc == 2);
    check_pin_plan();
    std::istringstream bad("10 123 https://storage.googleapis.com/storage/v1/b/b/o/x?alt=media&generation=124");
    try {
        sources(bad, 1);
        return 2;
    } catch (const std::invalid_argument&) {}
    Partition p{0, 96};
    assert(p.reserve(7, 32) == 0);
    assert(p.reserve(33, 32) == 32);
    assert(p.reserve(31, 0) == 65);
    p.finish();
    try {
        p.reserve(1, 0);
        return 3;
    } catch (const std::invalid_argument&) {}
    auto run = [&](auto stage) {
        std::vector<Source> parts(2);
        for (int i = 0; i < 2; ++i) {
            parts[i].url = std::string(argv[1]) + "/" + std::to_string(i);
            parts[i].size = (1ll << 35) + 211;
        }
        uint8_t out[128]{};
        size_t base = 1ull << 35;
        std::vector<Job> jobs{{0, 0, base + 3, 7, out + 1}, {1, 1, base + 21, 33, out + 33},
                              {2, 0, base + 97, 31, out + 68}};
        auto verify = [](const Job& j, uint8_t* dst) {
            for (size_t i = 0; i < j.bytes; ++i)
                assert(dst[i] == uint8_t(j.offset + i + j.source * 43));
        };
        assert(fill(parts, jobs, 1, stage, verify) == 71);
        for (const auto& job : jobs) verify(job, job.dst);
        assert(!out[0] && !out[8] && !out[32] && !out[66] && !out[67] && !out[99]);
    };
    try {
        run([](int) { return Direct{}; });
        run([](int) { return Deferred{}; });
    } catch (const Failure&) { return 7; }
}
