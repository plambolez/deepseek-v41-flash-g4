#pragma once

// One immutable source and one final address per job. The transport never
// receives a slot capacity as a read length, even when swaps are enabled.
#include "transport.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <istream>
#include <mutex>
#include <thread>
#include <vector>

namespace fmx_read {
using namespace ds41::download;

struct Job {
    int id, source;
    size_t offset, bytes;
    uint8_t* dst;
    size_t batch = SIZE_MAX;
};

struct Partition {
    size_t used = 0, capacity;
    size_t reserve(size_t bytes, size_t stride) {
        size_t slot = std::max(bytes, stride);
        if (!bytes || slot > capacity - used) throw std::invalid_argument("FMX1 allocation overflow");
        auto pos = used;
        used += slot;
        return pos;
    }
    void finish() const {
        if (used != capacity) throw std::invalid_argument("FMX1 allocation incomplete");
    }
};

// Plan before sorting jobs for the network. The existing partition order
// gives us one contiguous run of slots per tier. Keep each complete slot
// (including its swap padding) inside a single CUDA registration.
struct PinPlan {
    struct Range { uint8_t* base; size_t bytes; };
    std::vector<Range> ranges;

    void append(std::vector<Job>& jobs, uint8_t* base, size_t bytes, size_t stride,
                size_t reserved = 0, size_t target = 256 << 20) {
        if (!bytes) return;
        std::vector<Job*> slots;
        size_t end = reserved;
        for (auto& j : jobs) {
            if (j.dst < base || j.dst >= base + bytes) continue;
            if (j.dst != base + end) throw std::invalid_argument("noncontiguous FMX1 pin plan");
            size_t n = std::max(stride, j.bytes);
            if (n > bytes - end) break; // Leave the packet crossing the pin limit in place.
            slots.push_back(&j);
            end += n;
        }
        // An oversized packet shifts the alignment of all subsequent slots.
        // Pack the regular strides together within this same pinned prefix.
        std::stable_partition(slots.begin(), slots.end(), [=](const Job* j) { return j->bytes <= stride; });
        size_t start = 0, at = reserved;
        for (auto* j : slots) {
            if (at - start >= target && at % 4096 == 0) {
                ranges.push_back({base + start, at - start});
                start = at;
            }
            j->dst = base + at;
            j->batch = ranges.size() + 1;
            at += std::max(stride, j->bytes);
        }
        ranges.push_back({base + start, bytes - start});
    }
};

inline std::vector<Source> sources(std::istream& in, size_t count) {
    std::vector<Source> out(count);
    for (auto& s : out) {
        if (!(in >> s.size >> s.generation >> s.url) || s.size <= 0 || s.generation <= 0 ||
            !s.url.starts_with("https://storage.googleapis.com/storage/v1/b/") ||
            !s.url.ends_with("?alt=media&generation=" + std::to_string(s.generation)))
            throw std::invalid_argument("bad FMX1 source");
        s.system_ca_dir = true;
    }
    std::string extra;
    if (in >> extra) throw std::invalid_argument("unexpected extra FMX1 source");
    return out;
}

// A libcurl connection may be reused across immutable objects in the same
// bucket. All sources here have the same credential, origin and CA policy.
class Worker {
    std::unique_ptr<Reader> reader;
public:
    int read(const Source& src, const Job& job, uint8_t* dst) {
        for (int attempt = 0; ; ++attempt) {
            if (!reader) reader = std::make_unique<Reader>(src);
            else if (reader->source.url != src.url) {
                if (src.token != reader->source.token || src.etag != reader->source.etag)
                    throw std::invalid_argument("credential or validator changed");
                reader->source = src;
                reader->option(CURLOPT_URL, src.url.c_str());
            }
            try {
                // A single slow GET must not hold the final barrier for
                // tens of seconds. Retry into the same unpublished slot.
                reader->option(CURLOPT_TIMEOUT_MS, attempt == 3 ? 120000L : 2000L << attempt);
                read_into(*reader, job.offset, reinterpret_cast<char*>(dst), job.bytes);
                return attempt;
            } catch (const Failure& e) {
                if (attempt == 3 || (e.status && e.status != 408 && e.status != 429 && e.status < 500)) throw;
                reader.reset();
                std::this_thread::sleep_for(std::chrono::milliseconds(250 << attempt));
            }
        }
    }
};

// A stage belongs to exactly one worker. wait() also drains its last DMA
// before the caller can release the slab or expose any destination.
template<class Stage, class Validate>
size_t fill(const std::vector<Source>& src, const std::vector<Job>& jobs, int workers,
            Stage stage, Validate validate, std::atomic<size_t>* retries = nullptr) {
    if (workers < 1 || workers > 192) throw std::invalid_argument("invalid FMX1 worker count");
    std::atomic<size_t> next{0}, finished{0};
    std::atomic<bool> stop{false};
    std::mutex lock;
    std::exception_ptr error;
    auto work = [&](int i) {
        try {
            Worker client;
            auto slot = stage(i);
            size_t bytes = 0;
            while (!stop.load()) {
                auto k = next.fetch_add(1);
                if (k >= jobs.size()) break;
                const auto& job = jobs[k];
                slot.wait();
                auto* p = slot.target(job);
                int attempts = client.read(src.at(job.source), job, p);
                if (attempts && retries) *retries += attempts;
                validate(job, p);
                slot.submit(job);
                bytes += job.bytes;
            }
            slot.wait();
            finished += bytes;
        } catch (...) {
            stop = true;
            std::lock_guard guard(lock);
            if (!error) error = std::current_exception();
        }
    };
    {
        std::vector<std::jthread> pool;
        for (int i = 0; i < workers && size_t(i) < jobs.size(); ++i) pool.emplace_back(work, i);
    }
    if (error) std::rethrow_exception(error);
    return finished;
}

struct Direct {
    const std::atomic<size_t>* ready = nullptr;
    void wait() const {}
    uint8_t* target(const Job& j) const {
        if (ready) {
            for (size_t n = ready->load(); n < j.batch; n = ready->load()) ready->wait(n);
        }
        return j.dst;
    }
    void submit(const Job&) const {}
};
} // namespace fmx_read
