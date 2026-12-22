// CPU transfer probe. Parent supplies a private, pre-sized mmap and a validated range plan.
// No model format, CUDA context, persistent data or credential files in the client.
#include "transport.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <future>
#include <iostream>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using namespace ds41::download;
// A disposable file on scratch can be opened with O_DIRECT by the parent.
// Each worker reuses one aligned slot. Only the very last write may need padding.
constexpr size_t alignment = 4096;
size_t padded(int64_t bytes) { return (static_cast<size_t>(bytes) + alignment - 1) & ~(alignment - 1); }

void write_slot(int fd, char* slot, const Range& r) {
    size_t count = padded(r.bytes);
    std::memset(slot + r.bytes, 0, count - r.bytes);
    ssize_t n;
    do { n = pwrite(fd, slot, count, r.dst); } while (n < 0 && errno == EINTR);
    if (n < 0 || static_cast<size_t>(n) != count) throw std::runtime_error("incomplete scratch write");
}

int run(bool disk) {
    Source src;
    int fd, workers;
    size_t count;
    if (!std::getline(std::cin, src.url) || !std::getline(std::cin, src.token) ||
        !std::getline(std::cin, src.bucket) || !std::getline(std::cin, src.object) ||
        !(std::cin >> src.generation >> src.size >> fd >> workers >> count >> src.system_ca_dir) ||
        src.generation <= 0 || src.size <= 0 || workers < 1 || workers > 128 || !count || count > 1000000)
        throw std::runtime_error("invalid probe configuration");
    struct stat st{};
    if (fstat(fd, &st) || st.st_size <= 0) throw std::runtime_error("invalid output mapping");
    if (disk && (!S_ISREG(st.st_mode) || st.st_nlink != 0))
        throw std::runtime_error("scratch file must be private and unlinked");
    std::vector<Range> ranges(count);
    for (auto& r : ranges) {
        if (!(std::cin >> r.offset >> r.bytes >> r.dst) || r.offset < 0 || r.bytes <= 0 || r.dst < 0 ||
            r.offset > src.size - r.bytes || r.dst > st.st_size - r.bytes)
            throw std::runtime_error("invalid range");
    }
    // Require a disjoint, complete mapping, including when scheduling out of file order.
    auto ordered = ranges;
    std::sort(ordered.begin(), ordered.end(), [](const Range& a, const Range& b) { return a.dst < b.dst; });
    int64_t cursor = 0;
    size_t cap = 0;
    for (const auto& r : ordered) {
        if (r.dst != cursor) throw std::runtime_error("invalid destination coverage");
        if (disk && r.dst % alignment) throw std::runtime_error("unaligned scratch offset");
        cap = std::max(cap, padded(r.bytes));
        cursor += r.bytes;
    }
    if (cursor != st.st_size) throw std::runtime_error("incomplete destination");
    auto* out = disk ? nullptr : static_cast<char*>(mmap(nullptr, cursor, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    if (out == MAP_FAILED) throw std::runtime_error("mmap failed");
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    const auto epoch = Clock::now();
    std::vector<std::future<void>> pool;
    for (int i = 0; i < workers; ++i) {
        pool.emplace_back(std::async(std::launch::async, [&] {
            try {
                void* raw = nullptr;
                if (disk && posix_memalign(&raw, alignment, cap)) throw std::bad_alloc();
                std::unique_ptr<char, decltype(&std::free)> slot(static_cast<char*>(raw), std::free);
                Reader reader(src);
                while (!failed.load()) {
                    auto index = next.fetch_add(1);
                    if (index >= ranges.size()) break;
                    auto& r = ranges[index];
                    r.begin = elapsed(epoch);
                    reader.read(r, disk ? slot.get() : out + r.dst, epoch);
                    if (disk) write_slot(fd, slot.get(), r);
                    r.end = elapsed(epoch);
                }
            } catch (const std::exception& e) {
                if (!failed.exchange(true)) std::cerr << "transfer failed: " << e.what() << '\n';
            }
        }));
    }
    for (auto& worker : pool) worker.get();
    if (!disk) munmap(out, cursor);
    if (failed.load()) return 2;
    std::cout.precision(12);
    for (const auto& r : ranges)
        std::cout << r.begin << ' ' << r.headers << ' ' << r.first << ' ' << r.end << ' '
                  << r.connected << ' ' << r.secure << '\n';
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--pwrite")) return 1;
    try { return run(argc == 2); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
