#pragma once
#include <cstddef>
#include <cstdint>

namespace fastmx {
// All calls use a single GPU. Initialize once before serving, on the same device.
void gpu_init(const char* root);
void gpu_unpack(const uint8_t* const* src, uint8_t* dst, int count, void* stream);
void compact_unpack(const uint8_t* const* src, uint8_t* dst, int count, void* stream);
}  // namespace fastmx
