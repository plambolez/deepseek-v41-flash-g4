#pragma once
#include "basalt/kernels/cpu/swiglu.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cstdlib>

// FMX1 owns one 1214 expert tier on one card. Opt in at build time and
// select the archive at process launch. Without a directory use native packs.
namespace basalt::fmx {
inline constexpr int kMaxTiledRows = 16;   // engine capacity, independent of the model session cap
inline constexpr int kMaxSpillRows = 8;    // compact_dots shares one weight load across at most eight rows
#ifdef BASALT_FMX1
bool row_format();
inline bool enabled() {
    static const char* const dir = std::getenv("FASTMX_DIR");
    return dir && *dir;
}
#else
inline constexpr bool row_format() { return false; }
inline constexpr bool enabled() { return false; }
#endif

void plan(const char* path, uint64_t base, int layers, int experts, std::vector<int64_t>& first);
void attach(std::vector<int32_t>& slots, std::vector<int32_t>& owners);
void release();
uint64_t device_bytes();
uint64_t host_bytes();
const uint8_t* slot(int index);
const uint8_t* host(int layer, int expert);
bool packed(const uint8_t* ptr);
void decode(int layer, const int32_t* ids, int rows, int count, const uint8_t** dev, void* stream);
void prompt(int layer, const int* ids, int count, uint8_t* stage, uint8_t* dev, size_t stride,
            const void** gate_up, const void** down, void* stream);
void gu(const uint8_t* blob, const basalt::kernels::cpu::SwiGlu& glu, const void* const* act, int nt,
        float* const* out, int r0, int r1);
void dn(const uint8_t* blob, const void* const* act, int nt, float* const* out, int r0, int r1);

// A tile's restored weights stay live until the consumer has enqueued
// the corresponding native products on the same stream. The indices
// refer to the caller's distinct experts, not to the physical homes.
struct Tiles {
    void* context = nullptr;
    void (*enqueue)(void*, const int*, int, const uint8_t*) = nullptr;
    const int *start = nullptr, *token = nullptr, *row = nullptr;
    float limit = 0;
    const float* input = nullptr;
    const void* xq = nullptr;
    void* scratch = nullptr;
    float* out = nullptr;
    Tiles() = default;
    template <class F> explicit Tiles(F& f) : context(&f), enqueue([](void* ctx, const int* ids, int n, const uint8_t* p) {
        (*static_cast<F*>(ctx))(ids, n, p);
    }) {}
    void products(const uint8_t* const* src, const int* order, int count, void* stream,
                  void* down_ready = nullptr) const;
};
bool tiled();
bool fused();
// Set device entries for resident CPU1 hits before the CPU pool starts.
// With a window plan, idle PCIe can also take a temporary CPU1 spill.
void balance(int layer, const int32_t* ids, int count, const int* start,
             const uint8_t** dev, const uint8_t* const* host);
bool can_prefetch();
// A pre-attention estimate can only start a transfer. The ordinary
// router still chooses every expert and its weight.
struct Prediction {
    int32_t ids[kMaxTiledRows * 6];
    float weight[kMaxTiledRows * 6];
};
Prediction* prediction();
bool try_predict(int layer, int count, const uint8_t*& preload);
uint8_t* prefill_stage(int index, std::size_t bytes);
// A long single-session prompt may use part of the paired tier for
// activations. The exact compressed bytes stay in registered RAM until
// all of that prompt's streams are done. No expert changes processor.
size_t prompt_capacity();
bool begin_prompt(size_t bytes);
void* prompt_alloc(size_t bytes);
void end_prompt();
void decode_tiles(int layer, const int32_t* ids, int rows, int count,
                  const uint8_t** dev, void* stream, const Tiles& consumer);
}  // namespace basalt::fmx
