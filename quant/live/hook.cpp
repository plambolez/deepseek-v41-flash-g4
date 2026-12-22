// Disposable single-stream, no-draft experiment for the pinned 1214 G4.
// Construct and verify the host representation before accepting requests.
// After load, no expert file descriptor or mapping is needed by these hooks.
#include "hook.hpp"
#include "archive_layout.hpp"
#include "timing.hpp"
#include <atomic>
#include <chrono>
#include <omp.h>
namespace qtest {
using namespace trial;
namespace {
std::unique_ptr<Encoded[]> data;
std::unique_ptr<Model> table;
std::unique_ptr<uint8_t[]> scratch;
std::atomic<uint64_t> prefill, decode;
bool native_only = false;
constexpr int top = 6;

void trace_id(char phase, int id) {
    static auto* f = std::getenv("MX_ROUTES") ? std::fopen(std::getenv("MX_ROUTES"), "wx") : nullptr;
    if (!f && timed()) std::abort();
    if (f && std::fprintf(f, "%c %d\n", phase, id) < 0) std::abort();
}

void memory(int l, unsigned long long bytes) {
    std::ifstream mem("/proc/meminfo");
    std::string line;
    while (std::getline(mem, line) && !line.starts_with("MemAvailable:")) {
    }
    std::fprintf(stderr, "MX layer=%d host_bytes=%llu %s\n", l, bytes, line.c_str());
    std::fflush(stderr);
}

// Trusted, checksummed guest scratch only. Copy the entire CPU complement
// into anonymous storage and close the descriptor before any prompt.
void read_layer(const std::filesystem::path& dir, int l, const int32_t* slots, unsigned long long& total,
                int& checked) {
    auto file = dir / ((l < 10 ? "0" : "") + std::to_string(l));
    Shard shard;
    auto& at = shard.offsets;
    int fd = open(file.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0 || pread(fd, at, sizeof(at), 0) != sizeof(at) || at[0] != aligned(sizeof(at)) ||
        at[count_m] != std::filesystem::file_size(file))
        std::abort();
    int matrices = 0;
    for (int k = 0; k < count_m; ++k) {
        if (at[k] % 256 || at[k] > at[k + 1] || at[k + 1] - at[k] > 2 * matrix_bytes ||
            (at[k] == at[k + 1]) != (slots[l * experts + k / 3] >= 0))
            std::abort();
        matrices += at[k] != at[k + 1];
    }
    if (matrices != 270 * 3) std::abort();
#pragma omp parallel for num_threads(24) schedule(dynamic)
    for (int k = 0; k < count_m; ++k) {
        if (at[k] == at[k + 1]) continue;
        auto& a = data[l * count_m + k];
        a.bytes.resize(at[k + 1] - at[k]);
        size_t used = 0;
        while (used < a.bytes.size()) {
            ssize_t n = pread(fd, a.bytes.data() + used, a.bytes.size() - used, at[k] + used);
            if (n <= 0) std::abort();
            used += n;
        }
        a.attach(k % 3);
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (close(fd)) std::abort();
    checked += matrices / 3;
    total += at[count_m] - at[0];
}
} // namespace

void load(const char* path, uint64_t base, const int32_t* slots, int nl, int ne, int homes) {
    if (nl != layers || ne != experts || homes != 114 || data || base != 14680064) std::abort();
    table = std::make_unique<Model>(read_model(std::getenv("MX_TABLES"), !std::getenv("MX_KEEP_ZERO_SIGN")));
    data = std::make_unique<Encoded[]>(3 * num);
    if (!std::getenv("MX_WORKERS")) scratch = std::make_unique<uint8_t[]>(top * blob);
    const char* prepared = std::getenv("MX_ARCHIVE");
    int fd = prepared ? -1 : open(path, O_RDONLY);
    if (!prepared && fd < 0) std::abort();
    unsigned long long bytes = 0;
    int checked = 0;
    auto t = omp_get_wtime();
    // Oracle control only. Preload exactly the native CPU expert union from
    // an earlier trace. Any route outside this set aborts the experiment.
    bool selected[num]{};
    int expected = layers * (experts - homes);
    if (auto* list = std::getenv("MX_NATIVE_SET")) {
        if (prepared || scratch) std::abort();
        native_only = true;
        std::ifstream in(list);
        expected = 0;
        int id;
        char phase;
        while (in >> phase >> id) {
            if ((phase != 'p' && phase != 'd') || id < 0 || id >= num || slots[id] >= 0) std::abort();
            if (!selected[id]) ++expected;
            selected[id] = true;
        }
        if (!in.eof() || expected <= 0 || expected > 9000) std::abort();
    }
    for (int l = 0; l < layers; ++l) {
        if (prepared) {
            read_layer(prepared, l, slots, bytes, checked);
            memory(l, bytes);
            continue;
        }
        auto offset = base + l * layer_bytes;
        if (native_only) {
#pragma omp parallel for num_threads(24) schedule(dynamic) reduction(+ : bytes, checked)
            for (int e = 0; e < experts; ++e) {
                int id = l * experts + e;
                if (!selected[id]) continue;
                auto& w = data[3 * id].bytes;
                w.resize(blob);
                if (pread(fd, w.data(), blob, offset + blob * e) != blob) std::abort();
                bytes += blob;
                ++checked;
            }
            posix_fadvise(fd, offset, layer_bytes, POSIX_FADV_DONTNEED);
            memory(l, bytes);
            continue;
        }
        void* p = mmap(nullptr, layer_bytes, PROT_READ, MAP_PRIVATE, fd, offset);
        if (p == MAP_FAILED) std::abort();
        madvise(p, layer_bytes, MADV_SEQUENTIAL);
#pragma omp parallel for num_threads(24) schedule(dynamic) reduction(+ : bytes, checked)
        for (int e = 0; e < experts; ++e) {
            int id = l * experts + e;
            if (slots[id] >= 0) continue;
            for (int m = 0; m < 3; ++m) {
                const auto* src = static_cast<uint8_t*>(p) + blob * e + matrix_bytes * m;
                auto& w = data[3 * id + m];
                w.build(src, m, *table);
                w.verify(src, *table, m);
                bytes += w.bytes.size();
            }
            ++checked;
        }
        munmap(p, layer_bytes);
        posix_fadvise(fd, offset, layer_bytes, POSIX_FADV_DONTNEED);
        memory(l, bytes);
    }
    if (fd >= 0) close(fd);
    if (checked != expected) std::abort();
    std::fprintf(stderr, "MX ready mode=%s cpu=%d gpu=%d host_bytes=%llu build_s=%.4f source=%s\n",
                 native_only ? "oracle" : table->label.c_str(), checked, layers * homes, bytes, omp_get_wtime() - t,
                 native_only ? "subset"
                 : prepared  ? "archive"
                             : "native");
}

bool stage(int l, int e, uint8_t* dst, uint64_t size) {
    if (size != blob || !data || l < 0 || l >= layers || e < 0 || e >= experts) std::abort();
    auto* a = &data[(l * experts + e) * 3];
    trace_id('p', l * experts + e);
    if (native_only) {
        if (a->bytes.size() != size) std::abort();
        std::memcpy(dst, a->bytes.data(), blob);
        ++prefill;
        return true;
    }
    for (int m = 0; m < 3; ++m) {
        if (a[m].bytes.empty()) std::abort();
        for (int j = 0; j < groups(m); ++j) a[m].decode(dst + matrix_bytes * m + j * size_per(m) * 17, *table, j);
    }
    ++prefill;
    return true;
}

// Keep the GPU copy schedule. Parallelize over 16-row groups instead
// of assigning one complete expert to each of eight file reader threads.
void batch(int layer, const int* used, const int* indices, int count, uint8_t* dst, uint64_t stride,
           uint64_t size) {
    if (size != blob || stride < size || !data || layer < 0 || layer >= layers || count <= 0) std::abort();
    constexpr int gu = groups(0), total = 2 * gu + groups(2);
#pragma omp parallel for num_threads(24) schedule(static)
    for (int k = 0; k < count * total; ++k) {
        int q = indices[k / total], u = k % total, e = used[q];
        int m = std::min(u / gu, 2), j = u - gu * m;
        if (e < 0 || e >= experts) std::abort();
        auto& a = data[(layer * experts + e) * 3 + m];
        if (!u) trace_id('p', layer * experts + e);
        size_t off = matrix_bytes * m + j * size_per(m) * 17;
        if (native_only) {
            auto& w = data[(layer * experts + e) * 3].bytes;
            if (w.size() != blob) std::abort();
            std::memcpy(dst + stride * q + off, w.data() + off, size_per(m) * 17);
        } else {
            if (a.bytes.empty()) std::abort();
            a.decode(dst + stride * q + off, *table, j);
        }
    }
    prefill += count;
}

const uint8_t* handle(int layer, int expert) {
    if (!data || layer < 0 || layer >= layers || expert < 0 || expert >= experts) std::abort();
    auto* a = &data[(layer * experts + expert) * 3];
    if (a->bytes.empty()) std::abort();
    trace_id('d', layer * experts + expert);
    if (native_only) return a->bytes.data();
    return reinterpret_cast<const uint8_t*>(a);
}

bool compressed(const uint8_t* ptr) {
    auto x = reinterpret_cast<uintptr_t>(ptr);
    auto start = reinterpret_cast<uintptr_t>(data.get());
    return data && x >= start && x < start + 3 * num * sizeof(Encoded);
}
void group(const uint8_t* ptr, int role, int g, uint8_t* dst) {
    auto* a = reinterpret_cast<const Encoded*>(ptr);
    if (!compressed(ptr) || role < 0 || role >= 3 || g < 0 || g >= groups(role)) std::abort();
    auto start = timed() ? now() : 0;
    a[role].decode(dst, *table, g);
    if (start) time_group(role == 2, start);
}

void expand(int l, const int* ids, int count, const uint8_t** ptrs) {
    if (!data || count > top || l < 0 || l >= layers) std::abort();
    int selected[top], n = 0;
    for (int i = 0; i < count; ++i)
        if (ptrs[i]) {
            if (ids[i] < 0 || ids[i] >= experts || data[(l * experts + ids[i]) * 3].bytes.empty()) std::abort();
            selected[n++] = i;
            if (scratch) ptrs[i] = scratch.get() + blob * i;
        }
    if (!n) return;
    if (!scratch) {
        decode += n;
        if (l == layers - 1)
            std::fprintf(stderr, "MX worker prefill=%llu decode=%llu\n", (unsigned long long)prefill.load(),
                         (unsigned long long)decode.load());
        return;
    }
    constexpr int gu = F / 16, total = 2 * gu + N / 16;
#pragma omp parallel for num_threads(23) schedule(static)
    for (int k = 0; k < n * total; ++k) {
        int i = selected[k / total], u = k % total;
        int m = std::min(u / gu, 2), j = u - gu * m;
        auto& a = data[(l * experts + ids[i]) * 3 + m];
        a.decode(scratch.get() + blob * i + matrix_bytes * m + j * size_per(m) * 17, *table, j);
    }
    decode += n;
    if (l == layers - 1)
        std::fprintf(stderr, "MX prefill_expansions=%llu decode_expansions=%llu\n",
                     (unsigned long long)prefill.load(), (unsigned long long)decode.load());
}
} // namespace qtest
