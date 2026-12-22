#include "layer_trace.hpp"
// Single-G4 FMX1 expert storage and execution. Accept only trusted archives.
// Layout checks do not authenticate model data.
#include "basalt/fmx.hpp"
#include "device.hpp"
#include "fused.hpp"
#include "residency.hpp"
#ifdef FASTMX_STREAM
#include "fmx_stream.hpp"
#endif
#include "gpu.hpp"
#include "host.hpp"
#include "host_dot.hpp"
#include <cuda_runtime_api.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>

namespace basalt::fmx {
namespace {
constexpr int layers = 40, experts = 384, total = layers * experts;
constexpr size_t blob = 18800640, offset = 14680064, top = 6;
// Untiled mode and device.cu gpu_unpack accept up to 36 experts per batch (6 rows x 6).
// Tiled mode (FASTMX_TILE <= 36) streams wider verification windows (up to 16 rows) without growing scratch VRAM.
constexpr int max_gpu_batch = 36, max_pick = int(top) * kMaxTiledRows;
static_assert(max_gpu_batch == fastmx::max_entries);
static_assert(kMaxSpillRows == fastmx::max_columns);
enum class Mode { packed, native, oracle };

[[noreturn]] void fail(const char* why) {
    std::fprintf(stderr, "fastmx error: %s\n", why);
    std::abort();
}
void check(bool ok, const char* why) {
    if (!ok) fail(why);
}
void cuda_ok(cudaError_t result) {
    if (result != cudaSuccess) fail(cudaGetErrorString(result));
}

struct Shard {
    std::string path;
    std::array<uint64_t, experts + 1> at{};
    size_t size() const { return at.back() - at.front(); }
    size_t span(int e) const { return at[e + 1] - at[e]; }
    void read_index(const char* dir, const char* kind, int layer);
    void read_data(uint8_t* dst) const;
};

// A swap retains an uploaded compressed expert and writes the displaced
// expert over the now-free pinned source. All references use original
// logical IDs; physical addresses may move between windows.
struct Move {
    uint8_t* vram = nullptr;
    uint8_t* ram = nullptr;
    uint32_t out = 0, in = 0;
};

struct Policy {
    size_t stride = 0, ram_pad = 0, gpu_pad = 0;
    uint32_t len[total]{};
    int logical[total]{}, rank[total]{};
    double score[total]{}, threshold = 2;
    cudaEvent_t swapped[layers]{};
    bool pending[layers]{};
    uint64_t stats[4]{};
    uint64_t* counters = stats;
    void configure(size_t requested = 0);
    void retire(int l);
    void close();
    void select(int l, const int* ids, int count, const uint8_t* const* src, int n, Move* moves);
};

// The same logical CPU1 expert always uses CPU arithmetic. A single
// nonblocking stream moves a frequent one into VRAM, and its victim
// back into a registered CPU slot. New addresses are published at
// submission, but the next visit to that layer must retire its event.
struct CompactTier {
    using Layout = fastmx::CompactLayout<layers, experts>;
    std::unique_ptr<Layout> layout;
    double score[total]{};
    uint8_t *base = nullptr, *spare_device = nullptr, *spare_host = nullptr;
    cudaStream_t queue = nullptr;
    cudaEvent_t ready[layers]{};
    bool pending[layers]{};
    size_t hits = 0, exchanges = 0, busy = 0;
    int incoming = -1, slot = -1;

    bool contains(const uint8_t* p) const {
        return base && reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(base) < Layout::card_bytes;
    }
    void open() {
        cuda_ok(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
        for (auto& ev : ready) cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
    void retire(int l) {
        if (pending[l]) {
            cuda_ok(cudaEventSynchronize(ready[l]));
            pending[l] = false;
        }
    }
    void close() {
        if (!queue) return;
        cuda_ok(cudaStreamSynchronize(queue));
        for (auto& ev : ready) cuda_ok(cudaEventDestroy(ev));
        cuda_ok(cudaStreamDestroy(queue));
        std::fprintf(stderr, "fastmx compact hits=%zu exchanges=%zu busy=%zu\n", hits, exchanges, busy);
    }
    void select(int l, const int32_t* ids, int count, const uint8_t** dev, const uint8_t* const* host);
    void exchange(int l);
};

struct CompactBatch {
    const uint8_t* src[max_pick];
    int order[max_pick];
    int count = 0, rows = 0;
    void products(const Tiles& consumer, cudaStream_t st) const {
        if (!count) return;
        mxtrace::Span measure("kept", st);
        fastmx::paired_plans(src, order, count, consumer.start, consumer.token, consumer.row,
            [&](const fastmx::Groups& plan, int ng, int ne) {
                fastmx::compact_dots(plan, ng, ne, rows, consumer.limit, consumer.input,
                                     consumer.scratch, consumer.out, st);
            });
    }
};

// Cold experts are losslessly coded like the device tier, but their
// payloads remain on the host. A GPU slot is logical placement only.
struct Cold {
    bool pin = false, overlap = false;
    bool enabled = false;
    size_t count = 0, bytes = 0, stride = 0, slots = 0;
    uint8_t *base = nullptr, *upload = nullptr, *bounce = nullptr;
    uint8_t *temporary = nullptr, *loan = nullptr;
    size_t loan_size = 0, used = 0;
    cudaStream_t transfer = nullptr, promotion = nullptr;
    cudaEvent_t copied = nullptr, prefix = nullptr, gate_ready = nullptr;
    struct Bank {
        cudaEvent_t consumed = nullptr, retained = nullptr;
        uint8_t* data = nullptr;
    } bank[2];
    int banks = 1;
    unsigned next = 0;
    const uint8_t* guess = nullptr;
    size_t guessed = 0, issued = 0, correct = 0, wasted = 0;
    Bank& acquire(bool peek = false) {
        auto& b = bank[next % banks];
        if (!peek) ++next;
        cuda_ok(cudaStreamWaitEvent(transfer, b.consumed, 0));
        cuda_ok(cudaStreamWaitEvent(transfer, b.retained, 0));
        return b;
    }
    // A single driver publishes counters; the client samples them only
    // between responses. Prompt windows are counted on the decode path.
    uint64_t* counters = nullptr;
    uint64_t compact_count = 0, compact_bytes = 0;
    bool contains(const uint8_t* p, size_t n = 1) const {
        const auto address = reinterpret_cast<uintptr_t>(p);
        return (base && n <= bytes && address - reinterpret_cast<uintptr_t>(base) <= bytes - n) ||
               (temporary && n <= loan_size && address - reinterpret_cast<uintptr_t>(temporary) <= loan_size - n);
    }
    const uint8_t* prompt_ptr(const uint8_t* p) const {
        const auto off = reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(loan);
        return off < loan_size ? temporary + off : p;
    }
    void open(uint8_t* host, bool registered = false);
    void close();
    void prompt(const uint8_t** gpu, const uint8_t** cpu, int hot, int cold, int compact,
                uint8_t* dst, cudaStream_t stream);
    void unpack(const uint8_t** src, uint8_t* dst, int hot, int cold, cudaStream_t stream, bool prompt,
                const Move* moves = nullptr, const Tiles* consumer = nullptr, const int* order = nullptr,
                const CompactBatch* compact = nullptr);
};

struct State {
#ifdef FASTMX_STREAM
    fmx_stream::Archive archive;
    void stream_load();
    void place_compact(bool plain);
#endif
    Mode mode = Mode::packed;
    std::string model, dir;
    FILE* trace = nullptr;
    Shard cpu[layers], gpu[layers];
    bool selected[total]{};
    bool native_device[total]{};
    // Only the explicit full native control can exceed G4 capacity. Its
    // excess lives in an unnamed file, never in the served pack's hole.
    uint8_t* reference = nullptr;
    size_t reference_bytes = 0;
    bool upload_native(const uint8_t* p) const {
        return mode == Mode::oracle && cold.enabled &&
               (reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(ram) < ram_size - reference_bytes ||
                reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(reference) < reference_bytes);
    }
    bool cold_id[total]{};
    Cold cold;
    Prediction *h_pred = nullptr, *d_pred = nullptr;
    size_t predict_bytes = 0;
    std::unique_ptr<Policy> policy;
    size_t warm_size = 0;
    void classify(int l);
    const uint8_t* by_id[total]{};
    const uint8_t* by_slot[total]{};
    uint8_t *ram = nullptr, *vram = nullptr, *scratch = nullptr;
    size_t ram_size = 0, vram_size = 0, scratch_size = 0;
    int tile = 0;
    bool fused = false;
    bool balance = false;
    size_t spill_count = 0, spill_rows = 0, spill_bytes = 0;
    CompactTier hot;
    bool row_format = false;
    bool attached = false;
    size_t compact_pin = 0;
    bool compact_dma = false;
    std::vector<uint8_t*> registrations;
    cudaError_t register_ram(uint8_t* p, size_t n) {
        const auto result = cudaHostRegister(p, n, cudaHostRegisterDefault);
        if (result == cudaSuccess) registrations.push_back(p);
        return result;
    }
    void unregister_ram(size_t keep = 0) {
        while (registrations.size() > keep) {
            cudaHostUnregister(registrations.back());
            registrations.pop_back();
        }
    }
    size_t compact_limit() const;
    void pin_compact();
    bool gpu_id(int id) const { return cold_id[id] || gpu[id / experts].span(id % experts) != 0; }
    void read_set(const char* path);
    void load_packed();
    void load_reference();
};
std::unique_ptr<State> state;

struct File {
    int fd;
    explicit File(const std::string& path) : fd(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW)) {
        if (fd < 0) {
            std::perror(path.c_str());
            fail("open");
        }
    }
    void read(void* dst, size_t bytes, uint64_t from) const {
        size_t used = 0;
        while (used < bytes) {
            auto n = pread(fd, static_cast<uint8_t*>(dst) + used, bytes - used, from + used);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("short read");
            used += static_cast<size_t>(n);
        }
    }
    ~File() { close(fd); }
};

void Shard::read_index(const char* dir, const char* kind, int layer) {
    path = std::filesystem::path(dir) / kind / ((layer < 10 ? "0" : "") + std::to_string(layer));
    File f(path);
    f.read(at.data(), sizeof(at), 0);
#ifdef FASTMX_STREAM
    auto bytes = state->archive.shard_size(kind, layer);
    check(std::filesystem::file_size(path) == sizeof(at), "expected metadata-only index");
#else
    auto bytes = std::filesystem::file_size(path);
#endif
    check(at.front() == 4096 && at.back() == bytes, "bad layer size");
    for (int e = 0; e < experts; ++e)
        check(at[e] <= at[e + 1] && at[e + 1] % 256 == 0 && span(e) <= 2 * blob, "bad expert offsets");
}

void Shard::read_data(uint8_t* dst) const {
    File f(path);
    constexpr size_t step = 4 << 20;
    const auto n = size();
#pragma omp parallel for num_threads(24) schedule(dynamic)
    for (size_t i = 0; i < n; i += step) f.read(dst + i, std::min(n - i, step), at.front() + i);
    posix_fadvise(f.fd, 0, 0, POSIX_FADV_DONTNEED);
}

void record(char phase, int l, int rows, const int* ids, int n) {
    if (!state->trace) return;
    auto* out = state->trace;
    if (std::fprintf(out, "%c,%d,%d", phase, l, rows) < 0) fail("route trace");
    for (int k = 0; k < n; ++k)
        if (std::fprintf(out, ",%d", ids[k]) < 0) fail("route id");
    if (std::fputc('\n', out) == EOF || (l == layers - 1 && std::fflush(out))) fail("trace write");
}

void State::read_set(const char* path) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        char phase;
        int l, rows, e;
        check((row >> phase >> l >> rows) && (phase == 'p' || phase == 'd') && l >= 0 && l < layers,
              "bad oracle trace");
        int count = 0;
        while (row >> e) {
            check(e >= 0 && e < experts, "bad expert in oracle");
            selected[l * experts + e] = true;
            ++count;
        }
        check(row.eof() && count > 0 && (phase == 'p' ? rows == 0 : count == rows * 6), "bad oracle line");
    }
    check(in.eof(), "oracle read failed");
    // A cold trace can select more GPU-computed native weights than fit in VRAM.
    // Upload the excess on demand, leaving the arithmetic and grouping unchanged.
    for (int id = 0; id < total; ++id) {
        if (!selected[id]) continue;
        native_device[id] = gpu_id(id) && (!cold.enabled || (!cold_id[id] && vram_size + blob <= (77ull << 30)));
        (native_device[id] ? vram_size : ram_size) += blob;
    }
#ifdef FASTMX_STREAM
    constexpr size_t limit = ((150ull << 30) / blob) * blob;
    if (ram_size > limit && std::getenv("FASTMX_LARGE_ORACLE")) reference_bytes = ram_size - limit;
#endif
    check(ram_size && ram_size - reference_bytes <= (165ull << 30) && vram_size && vram_size <= (82ull << 30),
          "oracle too large or empty; use the native control");
}

uint8_t* device_alloc(size_t bytes) {
    void* ptr;
    cuda_ok(cudaMalloc(&ptr, bytes));
    return static_cast<uint8_t*>(ptr);
}

uint8_t* anonymous(size_t bytes) {
    auto ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(ptr != MAP_FAILED, "anonymous allocation");
    madvise(ptr, bytes, MADV_HUGEPAGE);
    return static_cast<uint8_t*>(ptr);
}

void Policy::configure(size_t requested) {
    auto& s = *state;
    check(s.cold.pin && s.cold.count, "FASTMX_SWAP requires FASTMX_COLD=pin");
    auto* size = std::getenv("FASTMX_SWAP_STRIDE");
    stride = requested ? requested : (size ? std::stoull(size) : 16406528);
    check(stride && stride % 256 == 0 && stride <= 2 * blob, "invalid swap stride");
    if (auto* text = std::getenv("FASTMX_SWAP_THRESHOLD")) threshold = std::stod(text);
    check(threshold >= 0 && threshold <= 128, "invalid swap threshold");
    auto* path = std::getenv("FASTMX_SWAP_PROFILE");
    File file(path ? path : "/opt/basalt/data/profiles/deepseek41-40x384.prof");
    std::array<std::array<uint16_t, 2>, total> order;
    file.read(order.data(), sizeof(order), 20);
    int seen[layers]{};
    for (auto [l, e] : order) {
        check(l < layers && e < experts && rank[l * experts + e] == 0, "bad swap rank file");
        rank[l * experts + e] = ++seen[l];
    }
    for (int id = 0; id < total; ++id) {
        if (!s.gpu_id(id)) continue;
        auto& shard = (s.cold_id[id] ? s.cpu : s.gpu)[id / experts];
        auto bytes = shard.span(id % experts);
        if (bytes < stride) (s.cold_id[id] ? ram_pad : gpu_pad) += stride - bytes;
    }
    s.cold.bytes += ram_pad;
    s.cold.stride = std::max(s.cold.stride, stride);
    s.ram_size += ram_pad;
    s.vram_size += gpu_pad;
    for (auto& ev : swapped) cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    if (auto* report = std::getenv("FASTMX_IO")) {
        int fd = ::open((std::string(report) + ".swaps").c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        check(fd >= 0 && !ftruncate(fd, sizeof(stats)), "swap counters");
        auto* p = mmap(nullptr, sizeof(stats), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        check(p != MAP_FAILED, "swap counter mapping");
        counters = static_cast<uint64_t*>(p);
    }
    std::fprintf(stderr, "fastmx swap stride=%zu host_padding=%zu gpu_padding=%zu threshold=%.3f\n",
                 stride, ram_pad, gpu_pad, threshold);
}

void Policy::retire(int l) {
    // Defer this wait until the layer returns, usually 39 layers later.
    // In particular, do not read a new cold header until its DMA completes.
    if (!pending[l]) return;
    { mxtrace::Host measure("swap_retire"); cuda_ok(cudaEventSynchronize(swapped[l])); }
    pending[l] = false;
}

void Policy::close() {
    for (int l = 0; l < layers; ++l) {
        retire(l);
        if (swapped[l]) cudaEventDestroy(swapped[l]);
    }
    if (counters != stats) munmap(counters, sizeof(stats));
}

void Policy::select(int l, const int* ids, int count, const uint8_t* const* src, int n, Move* moves) {
    auto& s = *state;
    int first = l * experts;
    bool active[experts]{};
    for (int i = 0; i < count; ++i) {
        check(ids[i] >= 0 && ids[i] < experts, "adaptive route index");
        active[ids[i]] = true;
    }
    constexpr double decay = 0.9892280131939755; // 2^(-1/64)
    for (int e = 0; e < experts; ++e)
        score[first + e] = score[first + e] * decay + active[e];
    auto better = [&](int a, int b) {
        return score[a] != score[b] ? score[a] > score[b] : rank[a] < rank[b];
    };
    int incoming[max_pick], order[max_pick], candidates = 0;
    for (int i = 0; i < n; ++i) {
        int id = -1;
        for (int j = 0; j < count; ++j) {
            int k = first + ids[j];
            if (s.by_id[k] == src[i]) { id = k; break; }
        }
        check(id >= 0 && len[id] && s.cold.contains(src[i]), "adaptive source");
        if (len[id] > stride) {
            ++counters[3];
            continue;
        }
        if (score[id] < threshold) continue;
        incoming[i] = id;
        order[candidates++] = i;
    }
    std::sort(order, order + candidates, [&](int a, int b) { return better(incoming[a], incoming[b]); });
    for (int j = 0; j < candidates; ++j) {
        int old = -1, i = order[j], fresh = incoming[i];
        for (int k = first; k < first + experts; ++k) {
            if (active[k - first] || !len[k] || len[k] > stride || s.cold.contains(s.by_id[k])) continue;
            if (old < 0 || better(old, k)) old = k;
        }
        if (old < 0 || score[fresh] < score[old] + threshold) break;
        moves[i] = {const_cast<uint8_t*>(s.by_id[old]), const_cast<uint8_t*>(s.by_id[fresh]), len[old], len[fresh]};
        std::swap(s.by_id[old], s.by_id[fresh]);
        std::swap(s.by_slot[logical[old]], s.by_slot[logical[fresh]]);
        ++counters[0];
        counters[1] += len[old];
        counters[2] += len[fresh];
        pending[l] = true;
    }
}

void State::classify(int l) {
    auto& shard = cpu[l];
#ifdef FASTMX_STREAM
    for (int e = 0; e < experts; ++e) {
        const int id = l * experts + e;
        auto kind = archive.kinds[id];
        check(kind < 4 && (kind == 1) == (gpu[l].span(e) != 0), "placement disagrees with offsets");
        cold_id[id] = kind == 3;
    }
#else
    File f(shard.path);
#pragma omp parallel for num_threads(24) schedule(dynamic)
    for (int e = 0; e < experts; ++e) {
        if (!shard.span(e)) continue;
        uint32_t magic;
        f.read(&magic, sizeof(magic), shard.at[e]);
        cold_id[l * experts + e] = magic == fastmx::gpu_magic;
    }
#endif
    for (int e = 0; e < experts; ++e) {
        if (!cold_id[l * experts + e]) continue;
        cold.count++;
        cold.bytes += shard.span(e);
        cold.stride = std::max(cold.stride, shard.span(e));
    }
}

// G4 exposes ~12 GiB of CMA pages that cannot back long-term pins.
// Pin each range before a download faults its pages. The tail uses
// the two existing pinned prompt stages, still in CPU1 format.
size_t State::compact_limit() const {
    constexpr size_t budget = 144ull << 30;
    // The final partial page of the cold partition also counts.
    return std::min(warm_size, budget - std::min(budget, cold.bytes)) & ~size_t(4095);
}

void State::pin_compact() {
    const auto* dma = std::getenv("FASTMX_COMPACT");
    const auto* win = std::getenv("FASTMX_WINDOW");
    compact_dma = mode == Mode::packed && cold.pin && cold.count && warm_size &&
                  (dma ? !std::strcmp(dma, "1") : hot.layout || (win && std::atoi(win) > 1));
    if (!compact_dma) return;
    const size_t n = compact_limit();
    if (!n) return;
    const auto before = omp_get_wtime();
    const auto result = register_ram(ram, n);
    if (result == cudaSuccess) compact_pin = n;
    else cudaGetLastError();
    std::fprintf(stderr, "fastmx compact registered_bytes=%zu cold_bytes=%zu seconds=%.4f status=%s\n",
                 compact_pin, cold.bytes, omp_get_wtime() - before, cudaGetErrorString(result));
}

void Cold::open(uint8_t* host, bool registered) {
    base = host;
    auto* n = std::getenv("FASTMX_COLD_SLOTS");
    slots = n ? std::atoi(n) : 6;
    check(slots && slots <= max_gpu_batch && bytes && stride, "bad cold staging capacity");
    // Double-buffer compressed uploads for the speculative path. The
    // no-draft startup image keeps its single bank and original footprint.
    banks = state->compact_dma && overlap ? 2 : 1;
    if (state->compact_dma) stride = std::max(stride, blob);
    upload = device_alloc(banks * slots * stride);
    if (pin && !registered) {
        auto result = state->register_ram(base, bytes);
#ifdef FASTMX_STREAM
        if (result == cudaErrorMemoryAllocation || result == cudaErrorNotSupported) {
            cudaGetLastError();
            std::fprintf(stderr, "fastmx registration unavailable: %s, disabling swaps\n", cudaGetErrorString(result));
            pin = false;
        } else
#endif
        cuda_ok(result);
    }
    if (!pin) cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&bounce), slots * stride, cudaHostAllocDefault));
    cuda_ok(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    cuda_ok(cudaStreamCreateWithFlags(&promotion, cudaStreamNonBlocking));
    cuda_ok(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
    for (int i = 0; i < banks; ++i) {
        bank[i].data = upload + i * slots * stride;
        cuda_ok(cudaEventCreateWithFlags(&bank[i].consumed, cudaEventDisableTiming));
        cuda_ok(cudaEventCreateWithFlags(&bank[i].retained, cudaEventDisableTiming));
    }
    if (state->tile) cuda_ok(cudaEventCreateWithFlags(&prefix, cudaEventDisableTiming));
    if (state->fused) cuda_ok(cudaEventCreateWithFlags(&gate_ready, cudaEventDisableTiming));
    std::fprintf(stderr, "fastmx cold mode=%s experts=%zu host_bytes=%zu slots=%zu stride=%zu "
                         "device_stage=%zu host_stage=%zu overlap=%d\n",
                 pin ? "pin" : "stage", count, bytes, slots, stride, banks * slots * stride,
                 pin ? size_t(0) : slots * stride, int(overlap));
}

void Cold::close() {
    if (!base) return;
    if (compact_count)
        std::fprintf(stderr, "fastmx compact DMA experts=%llu bytes=%llu\n",
                     (unsigned long long)compact_count, (unsigned long long)compact_bytes);
    if (counters) munmap(counters, 4 * sizeof(uint64_t));
    for (int i = 0; i < banks; ++i) {
        if (bank[i].consumed) {
            cudaEventSynchronize(bank[i].consumed);
            cudaEventDestroy(bank[i].consumed);
        }
        if (bank[i].retained) {
            cudaEventSynchronize(bank[i].retained);
            cudaEventDestroy(bank[i].retained);
        }
    }
    if (transfer) cudaStreamDestroy(transfer);
    if (promotion) cudaStreamDestroy(promotion);
    if (copied) cudaEventDestroy(copied);
    if (prefix) cudaEventDestroy(prefix);
    if (gate_ready) cudaEventDestroy(gate_ready);
    if (bounce) cudaFreeHost(bounce);
    if (upload) cudaFree(upload);
}

// Route both compressed host formats through the existing pinned upload
// queue. Native MMQ still sees exactly the original group/row order via
// gate_up and down. Submit device-resident work while H2D is in flight.
void Cold::prompt(const uint8_t** gpu, const uint8_t** cpu, int hot, int cold, int compact,
                  uint8_t* dst, cudaStream_t stream) {
    const uint8_t* input[max_gpu_batch];
    if (counters) counters[0] += cold;
    for (int first = 0; first < cold + compact; ) {
        int n = std::min(int(slots), cold + compact - first);
        const int paired = std::clamp(cold - first, 0, n);
        auto& b = acquire();
        for (int j = 0; j < n; ++j) {
            const int pos = first + j;
            const bool coded = pos < cold;
            const auto* p = coded ? gpu[hot + pos] : cpu[compact - 1 - (pos - cold)];
            size_t len = coded ? reinterpret_cast<const fastmx::Header*>(p)->end : fastmx::host_size(p);
            check(len <= stride && (!coded || contains(p, len)), "invalid compressed prompt transfer");
            auto* slot = b.data + j * stride;
            mxtrace::Span measure(coded ? "cold" : "compact_h2d", transfer, len);
            cuda_ok(cudaMemcpyAsync(slot, p, len, cudaMemcpyHostToDevice, transfer));
            input[j] = slot;
            if (coded) {
                if (counters) counters[1] += len;
            } else {
                ++compact_count;
                compact_bytes += len;
            }
        }
        cuda_ok(cudaEventRecord(copied, transfer));
        if (!first && hot) fastmx::gpu_unpack(gpu, dst, hot, stream);
        {
            mxtrace::Span wait("upload_wait", stream);
            cuda_ok(cudaStreamWaitEvent(stream, copied, 0));
        }
        auto* p = dst + (hot + first) * blob;
        if (paired) fastmx::gpu_unpack(input, p, paired, stream);
        if (n > paired) fastmx::compact_unpack(input + paired, p + paired * blob, n - paired, stream);
        cuda_ok(cudaEventRecord(b.consumed, stream));
        first += n;
    }
}

// Hot inputs precede cold inputs. The pointer plans preserve original
// expert order. A previous upload must finish before bounce reuse, and
// its unpack must finish before overwriting compressed device scratch.
// Both prefill and decode use this queue, potentially on distinct streams.
void Cold::unpack(const uint8_t** src, uint8_t* dst, int hot, int cold, cudaStream_t stream, bool prompt,
                  const Move* moves, const Tiles* consumer, const int* order,
                  const CompactBatch* compact) {
    const int cap = consumer ? state->tile : max_gpu_batch;
    // Distribute the tail across launches. A lone expert pays an entire
    // restore wave. Submitting the products here also hides them under
    // the cold upload, before the compute stream joins the copy stream.
    auto resident = [&] {
        int at = 0;
        while (at < hot) {
            const int left = hot - at;
            const int batches = (left + cap - 1) / cap;
            const int n = (left + batches - 1) / batches;
            if (consumer && state->fused) {
                consumer->products(src + at, order + at, n, stream);
            } else {
                fastmx::gpu_unpack(src + at, dst, n, stream);
                if (consumer) consumer->enqueue(consumer->context, order + at, n, dst);
            }
            at += n;
        }
    };
    if (!cold) {
        resident();
        if (compact) compact->products(*consumer, stream);
        return;
    }
    check(base && slots && hot + cold <= max_pick, "invalid cold batch");
    check(!consumer || (overlap && order), "invalid tiled transfer");
    if (counters) counters[prompt ? 0 : 2] += cold;
    while (cold) {
        const int n = std::min({int(slots), cold, cap});
        // The last 16 MB upload usually takes longer than the products
        // for its predecessors. At one or two uploads the resident group
        // often covers the entire wait, so avoid an extra tiny launch.
        const int early = consumer && (n >= 3 || (n == 2 && hot <= 5)) ? n - 1 : 0;
        const bool split_last = consumer && state->fused && !bounce;
        auto& b = acquire();
        bool retaining = false;
        if (bounce) cuda_ok(cudaEventSynchronize(copied));
        for (int i = 0; i < n; ++i) {
            auto* p = src[hot + i];
            check(contains(p), "non-cold upload");
            fastmx::Header header;
            std::memcpy(&header, p, sizeof(header));
            auto len = header.end;
            check(len <= stride && contains(p, len), "bad cold span");
            size_t pos = stride * i;
            if (bounce) {
                std::memcpy(bounce + pos, p, len);
                p = bounce + pos;
            }
            {
                const size_t sent = !prompt && !i && p == guess ? guessed : 0;
                if (sent) {
                    check(sent <= len, "invalid predicted prefix");
                    guess = nullptr;
                    if (counters) counters[3] -= sent;
                    mxtrace::Span hit("prediction_hit", transfer, sent);
                }
                mxtrace::Span measure("cold", transfer, len - sent);
                if (split_last && i == n - 1) {
                    // The ordered packet starts with all metadata. Both
                    // formats align the last vector read by gate/up.
                    const auto groups = header.length == fastmx::row::gu ? fastmx::row::gu_groups : 720u;
                    const size_t gu = fastmx::host::get32(p + header.offsets + groups * sizeof(unsigned));
                    check(gu < len, "cold expert matrix boundary");
                    if (sent < gu)
                        cuda_ok(cudaMemcpyAsync(b.data + pos + sent, p + sent, gu - sent, cudaMemcpyHostToDevice, transfer));
                    cuda_ok(cudaEventRecord(gate_ready, transfer));
                    const size_t done = std::max(gu, sent);
                    if (done < len)
                        cuda_ok(cudaMemcpyAsync(b.data + pos + done, p + done, len - done, cudaMemcpyHostToDevice, transfer));
                } else if (sent < len)
                    cuda_ok(cudaMemcpyAsync(b.data + pos + sent, p + sent, len - sent, cudaMemcpyHostToDevice, transfer));
            }
            if (i + 1 == early) cuda_ok(cudaEventRecord(prefix, transfer));
            src[hot + i] = b.data + pos;
            if (counters) counters[prompt ? 1 : 3] += len;
            if (moves && moves[i].vram) {
                // This host slot can be overwritten as soon as its own
                // upload lands. Evict on the reverse link while subsequent
                // H2D transfers and products continue on their own streams.
                const auto& m = moves[i];
                cuda_ok(cudaEventRecord(copied, transfer));
                cuda_ok(cudaStreamWaitEvent(promotion, copied, 0));
                { mxtrace::Span measure("eviction", promotion, m.out); cuda_ok(cudaMemcpyAsync(m.ram, m.vram, m.out, cudaMemcpyDeviceToHost, promotion)); }
                { mxtrace::Span measure("retention", promotion, m.in); cuda_ok(cudaMemcpyAsync(m.vram, src[hot + i], m.in, cudaMemcpyDeviceToDevice, promotion)); }
                retaining = true;
            }
        }
        cuda_ok(cudaEventRecord(copied, transfer));
        if (retaining) cuda_ok(cudaEventRecord(b.retained, promotion));
        if (moves) moves += n;
        if (overlap && hot) resident();
        if (compact) {
            compact->products(*consumer, stream);
            compact = nullptr;
        }
        if (early) {
            { mxtrace::Span measure("cold_wait", stream, 0); cuda_ok(cudaStreamWaitEvent(stream, prefix, 0)); }
            if (state->fused)
                consumer->products(src + hot, order + hot, early, stream);
            else {
                fastmx::gpu_unpack(src + hot, dst, early, stream);
                consumer->enqueue(consumer->context, order + hot, early, dst);
            }
        }
        { mxtrace::Span measure("cold_wait", stream); cuda_ok(cudaStreamWaitEvent(stream, split_last ? gate_ready : copied, 0)); }
        int skip = overlap ? hot + early : 0;
        if (consumer && state->fused)
            consumer->products(src + skip, order + skip, hot + n - skip, stream, split_last ? copied : nullptr);
        else
            fastmx::gpu_unpack(src + skip, consumer ? dst : dst + skip * blob, hot + n - skip, stream);
        cuda_ok(cudaEventRecord(b.consumed, stream));
        if (consumer) {
            if (!state->fused) consumer->enqueue(consumer->context, order + hot + early, n - early, dst);
            order += hot + n;
        }
        src += hot + n;
        if (!consumer) dst += (hot + n) * blob;
        cold -= n;
        hot = 0;
    }
}

// Optional verification during the GPU upload, before loading host experts.
// Compare every restored byte to the scalar decoder, using the existing
// scratch and still-unoccupied host destination. Exclude from load timings.
void verify_device(const Shard& shard, uint8_t* src, const uint8_t* const* device, uint8_t* scratch,
                   size_t capacity, size_t free, const fastmx::Tables& tables) {
    const uint8_t* ptr[max_gpu_batch];
    int ids[max_gpu_batch];
    int n = 0;
    check(capacity >= blob && capacity <= max_gpu_batch * blob && shard.size() + capacity <= free,
          "verification scratch");
    uint8_t* result = src + shard.size();
    for (int e = 0; e < experts; ++e) {
        if (shard.span(e)) {
            ids[n] = e;
            ptr[n++] = device[e];
        }
        if (!n || ((n + 1) * blob <= capacity && e + 1 < experts)) continue;
        fastmx::gpu_unpack(ptr, scratch, n, nullptr);
        cuda_ok(cudaMemcpy(result, scratch, n * blob, cudaMemcpyDeviceToHost));
#pragma omp parallel for num_threads(24) schedule(dynamic)
        for (int j = 0; j < n; ++j) {
            int id = ids[j];
            fastmx::gpu_verify(src + (shard.at[id] - shard.at.front()), shard.span(id), tables, result + j * blob);
        }
        n = 0;
    }
}

void State::load_packed() {
    fastmx::Tables tables;
    const auto path = dir + "/tables.bin";
    check(std::filesystem::file_size(path) == sizeof(tables), "bad GPU tables size");
    File(path).read(&tables, sizeof(tables), 0);
    fastmx::gpu_init(dir.c_str());
    if (fused) fastmx::init_dots(tables);
    // Give the registered region its own page boundary. Leave host
    // accounting in payload bytes and include padding when unmapping.
    if (cold.count) warm_size = (warm_size + 4095) & ~size_t(4095);
    ram = anonymous(warm_size + cold.bytes);
    pin_compact();
    vram = device_alloc(vram_size);
    // Reuse the still-empty CPU destination for uploads. Never coexist
    // with an extra layer-sized temporary when RAM approaches the floor.
    size_t warm_used = 0, cold_used = 0;
    for (bool device : {true, false}) {
        size_t used = 0;
        for (int l = 0; l < layers; ++l) {
            auto& shard = device ? gpu[l] : cpu[l];
            if (!shard.size()) continue;
            check(shard.size() <= ram_size, "temporary upload size");
            auto* p = device ? ram : ram + used;
            bool split = !device && cold.count;
            if (!split) shard.read_data(p);
            else {
                // Scatter each expert directly to its final span, avoiding
                // a full layer temporary at the high-water mark.
                File f(shard.path);
                for (int e = 0; e < experts; ++e) {
                    if (!shard.span(e)) continue;
                    int id = l * experts + e;
                    bool moved = cold_id[id];
                    auto& cursor = moved ? cold_used : warm_used;
                    by_id[id] = ram + (moved ? warm_size : 0) + cursor;
                    cursor += moved && policy ? std::max(shard.span(e), policy->stride) : shard.span(e);
                    check(cursor <= (moved ? cold.bytes : warm_size), "CPU partition overflow");
                }
#pragma omp parallel for num_threads(24) schedule(dynamic)
                for (int e = 0; e < experts; ++e)
                    if (shard.span(e)) f.read(const_cast<uint8_t*>(by_id[l * experts + e]), shard.span(e), shard.at[e]);
                posix_fadvise(f.fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            auto* dst = device ? vram + used : p;
#pragma omp parallel for num_threads(24) schedule(dynamic)
            for (int e = 0; e < experts; ++e) {
                if (!shard.span(e)) continue;
                size_t delta = shard.at[e] - shard.at.front();
                int id = l * experts + e;
                const auto* src = split ? by_id[id] : p + delta;
                bool coded = device || cold_id[id];
                check(coded ? fastmx::gpu_valid(src, shard.span(e)) :
                              fastmx::host_valid(src, shard.span(e)), "invalid packed expert");
                if (coded) {
                    fastmx::Header h;
                    std::memcpy(&h, src, sizeof(h));
                    if (policy) policy->len[id] = h.end;
                    check(fastmx::matches(h, tables),
                          "GPU block and shared tables disagree");
                }
                if (!split) by_id[id] = dst + delta;
            }
            if (device && policy) {
                for (int e = 0; e < experts; ++e) {
                    if (!shard.span(e)) continue;
                    size_t available = std::max(shard.span(e), policy->stride);
                    check(used + available <= vram_size, "device partition overflow");
                    auto* target = vram + used;
                    by_id[l * experts + e] = target;
                    cuda_ok(cudaMemcpy(target, p + (shard.at[e] - shard.at.front()), shard.span(e),
                                       cudaMemcpyHostToDevice));
                    used += available;
                }
            } else {
                if (device) cuda_ok(cudaMemcpy(dst, p, shard.size(), cudaMemcpyHostToDevice));
                used += shard.size();
            }
            if (device && std::getenv("FASTMX_VERIFY_GPU"))
                verify_device(shard, p, by_id + l * experts, scratch, scratch_size, ram_size, tables);
            if ((l + 1) % 4 == 0)
                std::fprintf(stderr, "fastmx %s layers=%d bytes=%zu\n", device ? "gpu" : "cpu", l + 1, used);
        }
        check(used == (device ? vram_size : ram_size - (policy ? policy->ram_pad : 0)), "incomplete load");
    }
    if (cold.count) {
        check(cold_used == cold.bytes && warm_used + cold_used == ram_size, "cold placement size");
        cold.open(ram + warm_size);
        if (std::getenv("FASTMX_VERIFY_GPU")) {
            int cap = std::min(6, int(scratch_size / blob));
            std::vector<uint8_t> result(cap * blob);
            const uint8_t* inputs[6];
            int batch[6], n = 0;
            for (int id = 0; id < total; ++id) {
                if (cold_id[id]) {
                    batch[n] = id;
                    inputs[n++] = by_id[id];
                }
                if (!n || (n < cap && id + 1 < total)) continue;
                cold.unpack(inputs, scratch, 0, n, nullptr, false);
                cuda_ok(cudaMemcpy(result.data(), scratch, n * blob, cudaMemcpyDeviceToHost));
#pragma omp parallel for num_threads(24) schedule(dynamic)
                for (int i = 0; i < n; ++i) {
                    int k = batch[i];
                    fastmx::gpu_verify(by_id[k], cpu[k / experts].span(k % experts), tables, result.data() + i * blob);
                }
                n = 0;
            }
        }
    }
    if (std::getenv("FASTMX_VERIFY_GPU"))
        std::fprintf(stderr, "fastmx verified every CUDA reconstruction against scalar decode\n");
}

void State::load_reference() {
    File f(model);
    check(std::filesystem::file_size(model) >= offset + total * blob, "short native pack");
    if (mode == Mode::native) {
        ram_size = total * blob;
        void* p = mmap(nullptr, ram_size, PROT_READ, MAP_PRIVATE, f.fd, offset);
        check(p != MAP_FAILED, "native mapping");
        ram = static_cast<uint8_t*>(p);
        for (int id = 0; id < total; ++id) by_id[id] = ram + id * blob;
        return;
    }
    // Trace-specific speed control, refuses any new route. No compressed
    // payload is used to calculate the reference on either processor.
    ram = anonymous(ram_size);
    vram = device_alloc(vram_size);
    size_t used[2]{};
    constexpr int batch = 16;
    auto temp = std::make_unique_for_overwrite<uint8_t[]>(batch * blob);
    for (int i = 0; i < total; i += batch) {
        size_t first = used[1];
        for (int id = i; id < i + batch; ++id) {
            if (!selected[id]) continue;
            bool device = native_device[id];
            by_id[id] = (device ? vram : ram) + used[device];
            used[device] += blob;
        }
#pragma omp parallel for num_threads(batch) schedule(dynamic)
        for (int id = i; id < i + batch; ++id) {
            if (!selected[id]) continue;
            auto* p = native_device[id] ? temp.get() + (by_id[id] - (vram + first)) : const_cast<uint8_t*>(by_id[id]);
            f.read(p, blob, offset + blob * id);
        }
        if (used[1] > first) cuda_ok(cudaMemcpy(vram + first, temp.get(), used[1] - first, cudaMemcpyHostToDevice));
        posix_fadvise(f.fd, offset + blob * i, blob * batch, POSIX_FADV_DONTNEED);
    }
    check(used[0] == ram_size && used[1] == vram_size, "oracle byte count");
}
#ifdef FASTMX_STREAM
#include "fmx_load.inc"
#endif
}  // namespace

void plan(const char* path, uint64_t base, int nl, int ne, std::vector<int64_t>& first) {
    const auto* dir = std::getenv("FASTMX_DIR");
    check(dir && *dir && !state && base == offset && nl == layers && ne == experts, "expected one 1214 tier");
    state = std::make_unique<State>();
    auto& s = *state;
    s.model = path;
    s.dir = dir;
    std::string version;
    std::ifstream done(s.dir + "/complete");
#ifdef FASTMX_STREAM
    check(std::getline(done, version) && version == "FMX1-stream", "expected streaming archive");
    s.archive.open(s.dir);
#else
    check(std::getline(done, version) && version == "FMX1", "incomplete archive");
#endif
    if (const char* mode = std::getenv("FASTMX_COLD")) {
        s.cold.enabled = true;
        s.cold.pin = !std::strcmp(mode, "pin");
        check(s.cold.pin || !std::strcmp(mode, "stage"), "expected FASTMX_COLD=pin or stage");
        auto* overlap = std::getenv("FASTMX_COLD_OVERLAP");
        s.cold.overlap = overlap && !std::strcmp(overlap, "1");
    }
    first.assign(layers + 1, 0);
    for (int l = 0; l < layers; ++l) {
        s.cpu[l].read_index(dir, "cpu", l);
        s.gpu[l].read_index(dir, "gpu", l);
#ifdef FASTMX_STREAM
        s.classify(l);
#else
        if (s.cold.enabled) s.classify(l);
#endif
        first[l + 1] = first[l];
        for (int e = 0; e < experts; ++e) {
            const bool gpu = s.gpu[l].span(e) != 0;
            check(gpu != (s.cpu[l].span(e) != 0), "need one home per expert");
            first[l + 1] += s.gpu_id(l * experts + e);
        }
    }
#ifdef FASTMX_STREAM
    check(!s.cold.count || s.cold.enabled, "missing cold configuration");
    s.cold.enabled = s.cold.count > 0;
    check(!std::getenv("FASTMX_NATIVE"), "native mapping of sparse files forbidden");
#else
    check(!s.cold.enabled || s.cold.count > 0, "missing cold experts");
#endif
#ifdef FASTMX_STREAM
    fastmx::Tables tables;
    File(s.dir + "/tables.bin").read(&tables, sizeof(tables), 0);
    s.row_format = tables.length == fastmx::row::gu;
#endif
    if (auto* set = std::getenv("FASTMX_ORACLE")) {
        check(!std::getenv("FASTMX_NATIVE"), "two reference modes");
        s.mode = Mode::oracle;
        s.read_set(set);
    } else if (std::getenv("FASTMX_NATIVE")) {
        s.mode = Mode::native;
    } else {
        for (int l = 0; l < layers; ++l) {
            s.ram_size += s.cpu[l].size();
            s.vram_size += s.gpu[l].size();
        }
        s.warm_size = s.ram_size - s.cold.bytes;
#ifdef FASTMX_STREAM
        if (s.archive.stride && s.cold.count) {
            s.policy = std::make_unique<Policy>();
            s.policy->configure(s.archive.stride);
        }
        if (s.cold.count) s.warm_size = (s.warm_size + 4095) & ~size_t(4095);
        check(s.warm_size + s.cold.bytes == s.archive.ram && s.vram_size == s.archive.device, "FMX1 sizing mismatch");
#else
        if (auto* opt = std::getenv("FASTMX_SWAP"); opt && !std::strcmp(opt, "1")) {
            s.policy = std::make_unique<Policy>();
            s.policy->configure();
        }
#endif
        check(s.ram_size && s.vram_size && s.ram_size < (173ull << 30) && s.vram_size < (90ull << 30),
              "archive size out of G4 range");
    }
    if (auto* trace = std::getenv("FASTMX_TRACE")) {
        s.trace = std::fopen(trace, "wx");
        check(s.trace != nullptr, "new private trace path required");
    }
    if (s.mode != Mode::oracle || s.cold.enabled) {
        const auto* w = std::getenv("FASTMX_WINDOW");
        auto window = w ? std::atoi(w) : 1;
        check(window >= 1 && window <= kMaxTiledRows, "window must be 1-16");
        s.scratch_size = top * window * blob;
        if (s.mode == Mode::packed) {
#ifdef FASTMX_STREAM
            // The row packet also fuses plain decode. Preserve the 2016d
            // one-row restore path for its original archive.
            if (s.cold.overlap) {
                s.fused = tables.width == 2 && tables.bits == 10 &&
                          (s.row_format || (window > 1 && tables.length == 1024));
            }
#endif
            if (auto* opt = std::getenv("FASTMX_FUSED")) {
                check(!std::strcmp(opt, "1") || !std::strcmp(opt, "0"), "FASTMX_FUSED=0 or 1");
                s.fused = !std::strcmp(opt, "1");
            }
        }
        if (auto* tile = std::getenv("FASTMX_TILE"); tile && window > 1 && s.mode == Mode::packed) {
            s.tile = std::atoi(tile);
            check(s.tile >= int(top) && s.tile <= max_gpu_batch, "FASTMX_TILE must be 6-36");
            check(!s.cold.count || s.cold.overlap, "FASTMX_TILE requires overlapping cold uploads");
            s.tile = std::min(s.tile, int(top) * window);
            s.scratch_size = size_t(s.tile) * blob;
        }
        if (s.fused) {
            check(!s.cold.count || s.cold.overlap, "fused decode requires overlapping cold uploads");
            check(!std::getenv("FASTMX_VERIFY_GPU"), "use a restore build for byte verification");
            if (!s.tile) s.tile = std::min<int>(16, top * window);
            s.scratch_size = 0;
            s.balance = window > 1;
        }
#ifdef FASTMX_STREAM
        const auto* compact = std::getenv("FASTMX_COMPACT");
        if (s.row_format && s.fused && s.policy && s.cold.pin && window <= kMaxSpillRows &&
            (!compact || !std::strcmp(compact, "1"))) s.place_compact(window == 1);
#endif
        // Native controls copy blobs directly. Only packed restores need the device.cu batch cap.
        check(s.mode != Mode::packed || s.tile || top * window <= max_gpu_batch,
              "FASTMX_WINDOW > 6 requires FASTMX_TILE or fused decode");
        if (const char* opt = std::getenv("FASTMX_BALANCE"))
            s.balance = !std::strcmp(opt, "1") && s.tile;
    }
#ifdef FASTMX_STREAM
    s.archive.loading = std::async(std::launch::async, [&s] { s.stream_load(); });
#endif
}

void attach(std::vector<int32_t>& slots, std::vector<int32_t>& owners) {
    auto& s = *state;
#ifdef FASTMX_STREAM
    const auto start = s.archive.begin;
    check(s.archive.loading.valid(), "repeated fastmx attach");
    s.archive.loading.get();
#else
    check(!s.ram && !s.scratch && !s.vram, "repeated fastmx attach");
    auto start = omp_get_wtime();
    if (s.scratch_size) s.scratch = device_alloc(s.scratch_size);
    if (s.mode == Mode::packed) s.load_packed();
    else s.load_reference();
#endif
    if (s.compact_pin && s.cold.pin) {
        if (s.hot.layout) s.hot.open();
        unsigned flags = 0;
        cuda_ok(cudaHostGetFlags(&flags, s.ram));
        cuda_ok(cudaHostGetFlags(&flags, s.cold.base));
    }
    // Both the streamed and local loaders are now finished, including
    // optional reconstruction checks. Count only serving traffic.
    if (auto* report = std::getenv("FASTMX_IO"); report && s.cold.base) {
        int fd = ::open(report, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        constexpr size_t extent = 4 * sizeof(uint64_t);
        check(fd >= 0 && !ftruncate(fd, extent), "cold counters");
        void* p = mmap(nullptr, extent, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        check(p != MAP_FAILED, "cold counter mapping");
        s.cold.counters = static_cast<uint64_t*>(p);
    }
    if (s.hot.layout && s.policy && s.cold.pin) {
        // At ~56 GB/s a 7 MiB prefix fits under the remaining attention.
        const char* text = std::getenv("FASTMX_PREDICT_MIB");
        const int mib = text ? std::stoi(text) : 7;
        check(mib >= 0 && mib <= 16, "invalid pre-attention prefix size");
        if (mib) {
            s.predict_bytes = size_t(mib) << 20;
            cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&s.h_pred), sizeof(Prediction), cudaHostAllocMapped));
            cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&s.d_pred), s.h_pred, 0));
            std::fill_n(s.h_pred->ids, max_pick, -1);
        }
    }
    check(slots.size() == total, "bad slot map");
    int n = 0;
    for (int id = 0; id < total; ++id)
        if (s.gpu_id(id)) {
            if (s.policy) s.policy->logical[id] = n;
            slots[id] = n;
            owners.at(n) = id % experts;
            s.by_slot[n++] = s.by_id[id];
        }
    check(owners.size() == size_t(n), "bad slot count");
    s.attached = true;
    std::fprintf(stderr, "fastmx ready mode=%s cpu=%d gpu=%d host_bytes=%zu gpu_bytes=%zu scratch_bytes=%zu load_s=%.4f\n",
                 s.mode == Mode::packed ? "resident" : s.mode == Mode::oracle ? "oracle" : "native",
                 total - n, n, s.ram_size, s.vram_size, s.scratch_size, omp_get_wtime() - start);
}

void release() {
    if (!state) return;
    auto& s = *state;
#ifdef FASTMX_STREAM
    if (s.archive.loading.valid()) s.archive.loading.wait();
#endif
    end_prompt();
    if (s.balance)
        std::fprintf(stderr, "fastmx balance experts=%zu rows=%zu bytes=%zu\n",
                     s.spill_count, s.spill_rows, s.spill_bytes);
    s.hot.close();
    if (s.policy) s.policy->close();
    if (s.h_pred) {
        std::fprintf(stderr, "fastmx predicted issued=%zu hits=%zu wasted=%zu\n",
                     s.cold.issued, s.cold.correct, s.cold.wasted);
        cudaFreeHost(s.h_pred);
    }
    s.cold.close();
    s.unregister_ram();
    if (s.scratch) cudaFree(s.scratch);
    if (s.vram) cudaFree(s.vram);
    if (s.reference) munmap(s.reference, s.reference_bytes);
    if (s.ram) munmap(s.ram, s.mode == Mode::packed ? s.warm_size + s.cold.bytes : s.ram_size - s.reference_bytes);
    if (s.trace) std::fclose(s.trace);
    state.reset();
}

uint64_t device_bytes() {
    return state ? state->vram_size + state->cold.banks * state->cold.slots * state->cold.stride : 0;
}
uint64_t host_bytes() { return state && state->mode != Mode::native ? state->ram_size : 0; }
const uint8_t* slot(int id) { return state->by_slot[id]; }
const uint8_t* host(int l, int e) {
    int id = l * experts + e;
    auto* ptr = state->by_id[id];
    check(ptr && !state->gpu_id(id), "unexpected host route");
    return ptr;
}

bool packed(const uint8_t* ptr) {
    return state && state->mode == Mode::packed &&
           reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(state->ram) < state->warm_size;
}

bool tiled() { return state && state->tile != 0; }
bool fused() { return state && state->fused; }
bool row_format() { return state && state->row_format; }

void CompactTier::select(int l, const int32_t* ids, int count, const uint8_t** dev, const uint8_t* const* host) {
    auto& s = *state;
    retire(l);
    incoming = -1;
    constexpr double decay = 0.9576032806985737; // 2^(-1/16)
    const int first = l * experts;
    bool active[experts]{};
    for (int e = 0; e < experts; ++e) score[first + e] *= decay;
    for (int i = 0; i < count; ++i) {
        if (dev[i] || !host[i]) continue;
        check(ids[i] >= 0 && ids[i] < experts, "compact route index");
        const int id = first + ids[i];
        active[ids[i]] = true;
        score[id] += 1;
        if (contains(host[i])) {
            dev[i] = host[i];
            ++hits;
        } else if (queue && score[id] >= 2 && (incoming < 0 || score[id] > score[incoming]) &&
                   packed(host[i]) && fastmx::host_size(host[i]) <= Layout::stride &&
                   size_t(host[i] - s.ram) + Layout::stride <= s.compact_pin) {
            incoming = id;
        }
    }
    slot = incoming < 0 ? -1 : layout->victim(l, incoming, active, score);
}

void CompactTier::exchange(int l) {
    if (slot < 0) return;
    auto& old = layout->owners[slot];
    slot = -1;
    auto status = cudaStreamQuery(queue);
    if (status == cudaErrorNotReady) {
        ++busy;
        return;
    }
    cuda_ok(status);
    auto& s = *state;
    auto* p = const_cast<uint8_t*>(s.by_id[incoming]);
    auto* v = const_cast<uint8_t*>(s.by_id[old]);
    check(contains(v) && packed(p), "bad compact exchange");
    // The incoming source may still feed this window's CPU workers.
    // Evict into the previous spare, never over a live CPU input.
    cuda_ok(cudaMemcpyAsync(spare_device, p, fastmx::host_size(p), cudaMemcpyHostToDevice, queue));
    cuda_ok(cudaMemcpyAsync(spare_host, v, Layout::stride, cudaMemcpyDeviceToHost, queue));
    cuda_ok(cudaEventRecord(ready[l], queue));
    pending[l] = true;
    s.by_id[old] = spare_host;
    s.by_id[incoming] = spare_device;
    spare_host = p;
    spare_device = v;
    old = incoming;
    ++exchanges;
}

// First publish any resident CPU1 hits. Additional one-window spills
// still use the original CPU/PCIe cost estimate and do not change homes.
void balance(int l, const int32_t* ids, int count, const int* start, const uint8_t** dev, const uint8_t* const* host) {
    auto& s = *state;
    if (s.hot.layout) s.hot.select(l, ids, count, dev, host);
    if (!start || !s.balance || !s.compact_pin || !s.cold.pin || s.cold.banks < 2) return;
    int cpu = 0, gpu = 0, dma = 0;
    for (int i = 0; i < count; ++i) {
        int n = start[i + 1] - start[i];
        if (!dev[i]) cpu += 110 + 35 * (n - 1);
        else {
            gpu += (s.fused ? 42 : 34) + 10 * (n - 1);
            if (s.cold.contains(dev[i])) dma += 290;
        }
    }
    gpu += s.fused ? 105 : 40;
    for (int j = 0; j < std::min<int>(3, s.cold.slots); ++j) {
        int best = -1, cost = 0;
        for (int i = 0; i < count; ++i) {
            if (dev[i] || !packed(host[i]) || fastmx::host::get32(host[i]) != fastmx::host::magic) continue;
            size_t len = fastmx::host_size(host[i]);
            if (len > s.cold.stride || size_t(host[i] - s.ram) + len > s.compact_pin) continue;
            int us = 110 + 35 * (start[i + 1] - start[i] - 1);
            if (us > cost) { best = i; cost = us; }
        }
        if (best < 0 || std::max(gpu, dma + 320) + 100 >= cpu) break;
        // The CPU pool skips a device entry. decode_impl recognizes this
        // CPU1 pointer and emits the same row via the GPU spill kernel.
        dev[best] = host[best];
        cpu -= cost;
        dma += 320;
        gpu += 55;
    }
}

static void spill(int rows, const int* order, const uint8_t* const* dev, int count,
                  const Tiles& consumer, cudaStream_t stream) {
    auto& s = *state;
    auto& c = s.cold;
    auto& b = c.acquire();
    fastmx::Groups plan{};
    int entries = 0;
    for (int j = 0; j < count; ++j) {
        const int i = order[j];
        const auto* p = dev[i];
        const auto len = fastmx::host_size(p);
        auto* target = b.data + j * c.stride;
        mxtrace::Span measure("spill_h2d", c.transfer, len);
        cuda_ok(cudaMemcpyAsync(target, p, len, cudaMemcpyHostToDevice, c.transfer));
        auto& g = plan.expert[j];
        g.paired = target;
        g.first = entries;
        g.count = consumer.start[i + 1] - consumer.start[i];
        check(rows <= kMaxSpillRows && g.count > 0 && g.count <= rows, "bad compact spill rows");
        for (int k = 0; k < g.count; ++k) {
            g.token[k] = consumer.token[consumer.start[i] + k];
            g.dst[k] = consumer.row[consumer.start[i] + k];
        }
        entries += g.count;
        s.spill_bytes += len;
    }
    s.spill_count += count;
    s.spill_rows += entries;
    cuda_ok(cudaEventRecord(c.copied, c.transfer));
    {
        mxtrace::Span wait("spill_wait", stream);
        cuda_ok(cudaStreamWaitEvent(stream, c.copied, 0));
    }
    mxtrace::Span measure("spill_products", stream);
    fastmx::compact_dots(plan, count, entries, rows, consumer.limit, consumer.input,
                        consumer.scratch, consumer.out, stream);
    cuda_ok(cudaEventRecord(b.consumed, stream));
}

void Tiles::products(const uint8_t* const* src, const int* order, int count, void* stream, void* down_ready) const {
    // Keep every launch on the same stream and retain the split packet's down-plane fence.
    fastmx::paired_plans(src, order, count, start, token, row, [&](const fastmx::Groups& plan, int ng, int ne) {
        fastmx::paired_dots(plan, ng, ne, limit, xq, scratch, out, stream, down_ready);
    });
}

Prediction* prediction() { return state ? state->d_pred : nullptr; }

// Called only during the existing host wait for the definitive IDs.
// There is no separate wait for a prediction. A missed prefix is
// overwritten in transfer-stream order before it can ever be consumed.
bool try_predict(int layer, int count, const uint8_t*& preload) {
    auto& s = *state;
    const auto* pred = s.h_pred;
    const volatile int32_t* ids = pred->ids;
    if (count < 1 || count > max_pick || count % top) return true;
    for (int i = 0; i < count; ++i) if (ids[i] < 0) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    auto& c = s.cold;
    int best = -1, warm = -1;
    // Rank within a row by the lead over the last selected expert,
    // independently on each bus. Both hints are allowed to miss.
    float cpu_margin = -1, dma_margin = -1;
    for (int i = 0; i < count; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= experts) continue;
        const int id = layer * experts + e;
        const float gap = pred->weight[i] - pred->weight[(i / top + 1) * top - 1];
        if (packed(s.by_id[id]) && gap > cpu_margin) {
            warm = id;
            cpu_margin = gap;
        } else if (c.contains(s.by_id[id]) && gap > dma_margin) {
            best = id;
            dma_margin = gap;
        }
    }
    if (warm != -1) {
        s.hot.retire(layer);
        preload = s.by_id[warm];
    }
    if (best < 0 || c.loan) return true;
    s.policy->retire(layer);
    auto& bank = c.acquire(true);
    c.guess = s.by_id[best];
    c.guessed = std::min<size_t>(s.predict_bytes, s.policy->len[best]);
    check(c.guessed && c.guessed <= c.stride && c.contains(c.guess, c.guessed), "bad predicted range");
    mxtrace::Span measure("prediction", c.transfer, c.guessed);
    cuda_ok(cudaMemcpyAsync(bank.data, c.guess, c.guessed, cudaMemcpyHostToDevice, c.transfer));
    ++c.issued;
    if (c.counters) c.counters[3] += c.guessed;
    return true;
}

bool can_prefetch() { return state && state->compact_dma && state->cold.pin; }

// Restored-weight control only. Windows and prompt stages use the same
// slots at different times. The additional read-ahead stages own separate
// storage. Full fusion has no restored decode weights to lend.
// The planner may run before the asynchronous tier has attached.
uint8_t* prefill_stage(int i, size_t bytes) {
    if (!state || !state->attached || !tiled() || bytes > state->scratch_size / 2) return nullptr;
    check(i == 0 || i == 1, "bad prefill buffer");
    return state->scratch + i * bytes;
}

size_t prompt_capacity() {
    if (!state || !state->attached || !state->cold.pin || !state->policy) return 0;
    // Leave room for the guest, parked conversations, image processing
    // and Engram. Registration must not depend on swap or a second load.
    std::ifstream in("/proc/meminfo");
    std::string key, rest;
    size_t kb = 0;
    while (in >> key >> kb) {
        if (key == "MemAvailable:") {
            constexpr size_t keep = 3ull << 30;
            return std::min<size_t>(3ull << 30, kb * 1024 > keep ? kb * 1024 - keep : 0);
        }
        std::getline(in, rest);
    }
    return 0;
}

bool begin_prompt(size_t bytes) {
    auto& s = *state;
    auto& c = s.cold;
    check(!c.loan && s.attached, "overlapping prompt workspaces");
    if (!bytes) return true;
    if (bytes > s.vram_size || bytes > prompt_capacity()) return false;
    // Choose a physical slot boundary after draining all promotions. This
    // includes oversized slots, and keeps both logical maps immutable.
    for (int l = 0; l < layers; ++l) s.policy->retire(l);
    size_t begin = 0;
    for (auto* ptr : s.by_id) {
        auto off = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(s.vram);
        if (off <= s.vram_size - bytes && off > begin) begin = off;
    }
    size_t n = s.vram_size - begin;
    if (n > bytes + 2 * blob) return false;
    if (cudaHostAlloc(reinterpret_cast<void**>(&c.temporary), n, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    c.loan = s.vram + begin;
    c.loan_size = n;
    c.used = 0;
    cuda_ok(cudaMemcpy(c.temporary, c.loan, n, cudaMemcpyDeviceToHost));
    std::fprintf(stderr, "fastmx prompt loan bytes=%zu\n", n);
    return true;
}

void* prompt_alloc(size_t bytes) {
    if (!state) return nullptr;
    auto& c = state->cold;
    const auto n = (bytes + 255) & ~size_t(255);
    if (!c.loan || n > c.loan_size - c.used) return nullptr;
    auto* p = c.loan + c.used;
    c.used += n;
    return p;
}

void end_prompt() {
    if (!state || !state->cold.loan) return;
    auto& c = state->cold;
    cuda_ok(cudaMemcpy(c.loan, c.temporary, c.loan_size, cudaMemcpyHostToDevice));
    cuda_ok(cudaFreeHost(c.temporary));
    c.temporary = c.loan = nullptr;
    c.loan_size = c.used = 0;
}

static void decode_impl(int l, const int32_t* ids, int rows, int count, const uint8_t** dev, void* stream,
                        const Tiles* consumer) {
    auto& s = *state;
    check(!s.cold.loan, "decode while prompt borrows paired weights");
    check(l >= 0 && l < layers && rows >= 1 && rows <= kMaxTiledRows && count >= 0 && count <= rows * int(top),
          "invalid decode shape");
    check(s.mode != Mode::packed || consumer || top * rows <= max_gpu_batch, "untiled FMX1 decode supports at most 6 rows");
    record('d', l, rows, ids, rows * 6);
    if (s.mode == Mode::oracle) {
        for (int k = 0; k < count; ++k) {
            if (!dev[k] || !s.upload_native(dev[k])) continue;
            check((k + 1) * blob <= s.scratch_size, "native verification window exceeds scratch");
            auto* p = s.scratch + k * blob;
            cuda_ok(cudaMemcpyAsync(p, dev[k], blob, cudaMemcpyHostToDevice, (cudaStream_t)stream));
            dev[k] = p;
        }
        return;
    }
    if (s.policy) s.policy->retire(l);
    const uint8_t* work[max_pick];
    int order[max_pick];
    int extra[3], extras = 0;
    CompactBatch kept;
    kept.rows = rows;
    int n = 0, hot = 0;
    for (int pass = 0; pass <= int(s.cold.base != nullptr); ++pass) {
        for (int k = 0; k < count; ++k) {
            if (!dev[k] || s.cold.contains(dev[k]) != bool(pass)) continue;
            if (consumer && s.hot.contains(dev[k])) {
                kept.src[kept.count] = dev[k];
                kept.order[kept.count++] = k;
                continue;
            }
            if (consumer && s.balance && packed(dev[k])) {
                check(extras < 3 && consumer->input && consumer->start, "bad compact spill");
                extra[extras++] = k;
                continue;
            }
            check(consumer || size_t(n + 1) * blob <= s.scratch_size, "decode window larger than FASTMX_WINDOW");
            work[n] = dev[k];
            if (consumer) order[n] = k;
            else dev[k] = s.scratch + n * blob;
            ++n;
        }
        if (!pass) hot = n;
    }
    if (s.h_pred) {
        // The real router runs after the estimate's publication, so it
        // is now safe to clear these sentinels for the next graph.
        std::fill_n(s.h_pred->ids, max_pick, -1);
        if (s.cold.guess) {
            int k = hot;
            while (k < n && work[k] != s.cold.guess) ++k;
            if (k == n) {
                s.cold.wasted += s.cold.guessed;
                s.cold.guess = nullptr;
            } else {
                ++s.cold.correct;
                std::swap(work[k], work[hot]);
                std::swap(order[k], order[hot]);
            }
        }
    }
    if (s.policy) {
        Move moves[max_pick]{};
        s.policy->select(l, ids, rows * 6, work + hot, n - hot, moves);
        // The current route IDs have landed before this call, so all
        // earlier layer products on this stream are complete. No active
        // expert can be a victim. The slot maps change for later visits.
        s.cold.unpack(work, s.scratch, hot, n - hot, (cudaStream_t)stream, false, moves, consumer, order, kept.count ? &kept : nullptr);
        if (s.policy->pending[l]) cuda_ok(cudaEventRecord(s.policy->swapped[l], s.cold.promotion));
    } else if (s.mode == Mode::packed)
        s.cold.unpack(work, s.scratch, hot, n - hot, (cudaStream_t)stream, false, nullptr, consumer, order, kept.count ? &kept : nullptr);
    else
        for (int i = 0; i < n; ++i)
            cuda_ok(cudaMemcpyAsync(s.scratch + i * blob, work[i], blob, cudaMemcpyHostToDevice, (cudaStream_t)stream));
    if (extras) spill(rows, extra, dev, extras, *consumer, static_cast<cudaStream_t>(stream));
    if (s.hot.layout) s.hot.exchange(l);
}

void decode(int l, const int32_t* ids, int rows, int count, const uint8_t** dev, void* stream) {
    decode_impl(l, ids, rows, count, dev, stream, nullptr);
}

void decode_tiles(int l, const int32_t* ids, int rows, int count, const uint8_t** dev, void* stream,
                  const Tiles& consumer) {
    check(tiled() && (consumer.enqueue || fused()) && size_t(rows) * top <= max_pick, "missing tiled consumer");
    decode_impl(l, ids, rows, count, dev, stream, &consumer);
}

void prompt(int l, const int* ids, int count, uint8_t* stage, uint8_t* dev, size_t stride,
            const void** gate_up, const void** down, void* stream) {
    auto& s = *state;
    check(l >= 0 && l < layers && stride == blob && count > 0 && count <= 32, "prefill batch");
    record('p', l, 0, ids, count);
    if (s.policy) s.policy->retire(l);
    s.hot.retire(l);
    // Group GPU weights and host weights physically. The original logical
    // order survives in gate_up/down, so the existing MMQ products and
    // output reduction consume exactly the same expert and token maps.
    const uint8_t *gpu[32], *cpu[32], *resident[32];
    int ng = 0, nc = 0, cold = 0, local = 0;
    int deferred[32];
    if (s.hot.layout) {
        for (int q = 0; q < count; ++q) {
            check(ids[q] >= 0 && ids[q] < experts, "prefill expert index");
            const auto* p = s.by_id[l * experts + ids[q]];
            if (!s.hot.contains(p)) continue;
            resident[local] = p;
            gate_up[q] = dev + local * blob;
            down[q] = dev + local * blob + 2 * (blob / 3);
            ++local;
        }
        if (local) fastmx::compact_unpack(resident, dev, local, stream);
        dev += local * blob;
    }
    for (int q = 0; q < count; ++q) {
        check(ids[q] >= 0 && ids[q] < experts, "prefill expert index");
        int id = l * experts + ids[q];
        if (s.hot.contains(s.by_id[id])) continue;
        auto* p = s.cold.prompt_ptr(s.by_id[id]);
        check(p != nullptr, "unseen oracle prefill route");
        const uint8_t* dst;
        if (s.cold.contains(p)) {
            deferred[cold++] = q;
            continue;
        }
        if (s.gpu_id(id)) {
            dst = s.mode == Mode::oracle && !s.upload_native(p) ? p : dev + ng * blob;
            if (s.upload_native(p))
                cuda_ok(cudaMemcpyAsync(dev + ng * blob, p, blob, cudaMemcpyHostToDevice, (cudaStream_t)stream));
            gpu[ng++] = p;
        } else {
            cpu[nc++] = p;
            dst = dev + (count - local - nc) * blob;
        }
        gate_up[q] = dst;
        down[q] = dst + 2 * (blob / 3);
    }
    for (int i = 0; i < cold; ++i) {
        int q = deferred[i];
        gpu[ng + i] = s.cold.prompt_ptr(s.by_id[l * experts + ids[q]]);
        gate_up[q] = dev + (ng + i) * blob;
        down[q] = dev + (ng + i) * blob + 2 * (blob / 3);
    }
    check(ng + nc + cold + local == count, "prefill partition");
    if (s.compact_dma && s.cold.pin && nc && std::all_of(cpu, cpu + nc, [&](const uint8_t* p) {
            return fastmx::host::get32(p) == fastmx::host::magic &&
                   fastmx::host_size(p) <= std::min(blob, s.cold.stride);
        })) {
        // An expert crossing the registration boundary also goes through
        // staging. The owner waits on B.copied before reusing this stage.
        int bounce[32], nb = 0;
        for (int q = 0; q < nc; ++q)
            if (size_t(cpu[q] - s.ram) + fastmx::host_size(cpu[q]) > s.compact_pin) bounce[nb++] = q;
        if (nb) {
            mxtrace::Host staging("compact_stage");
            constexpr size_t slice = 256 << 10;
            constexpr int parts = (blob + slice - 1) / slice;
#pragma omp parallel for num_threads(16) schedule(static)
            for (int j = 0; j < nb * parts; ++j) {
                int q = bounce[j / parts];
                size_t at = size_t(j % parts) * slice, len = fastmx::host_size(cpu[q]);
                if (at < len) std::memcpy(stage + q * blob + at, cpu[q] + at, std::min(len - at, slice));
            }
            for (int j = 0; j < nb; ++j) cpu[bounce[j]] = stage + bounce[j] * blob;
        }
        s.cold.prompt(gpu, cpu, ng, cold, nc, dev, static_cast<cudaStream_t>(stream));
        return;
    }
    if (s.mode == Mode::packed) s.cold.unpack(gpu, dev, ng, cold, (cudaStream_t)stream, true);
    ng += cold;
    if (s.mode == Mode::native)
        for (int q = 0; q < ng; ++q)
            cuda_ok(cudaMemcpyAsync(dev + q * blob, gpu[q], blob, cudaMemcpyHostToDevice, (cudaStream_t)stream));
    if (nc == 0) return;
    mxtrace::Host unpack_host("compact_expand");
    // 16 rows per tile, aligned with the scale exception directory.
    constexpr int tiles = fastmx::host::groups;
#pragma omp parallel for num_threads(24) schedule(static)
    for (int j = 0; j < nc * tiles; ++j) {
        int q = j / tiles;
        int t = j % tiles;
        int b = fastmx::host::group_start(t), size = fastmx::host::group_start(t + 1) - b;
        auto* dst = stage + (nc - 1 - q) * blob;
        if (s.mode == Mode::packed) fastmx::host_unpack_rows(cpu[q], dst, b, size);
        else std::memcpy(dst + 17 * b, cpu[q] + 17 * b, size * 17);
    }
    unpack_host.end();
    { mxtrace::Span measure("expanded_h2d", stream, nc*blob); cuda_ok(cudaMemcpyAsync(dev + ng * blob, stage, nc * blob, cudaMemcpyHostToDevice, (cudaStream_t)stream)); }
}

void gu(const uint8_t* blob_ptr, const basalt::kernels::cpu::SwiGlu& glu, const void* const* act, int nt,
        float* const* out, int r0, int r1) {
    fastmx::host_gu(blob_ptr, glu, act, nt, out, r0, r1);
}
void dn(const uint8_t* blob_ptr, const void* const* act, int nt, float* const* out, int r0, int r1) {
    fastmx::host_down(blob_ptr, act, nt, out, r0, r1);
}
}  // namespace basalt::fmx
