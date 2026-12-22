#pragma once
#include <cstdlib>
#include <cstdint>
namespace qtest {
inline bool resident() { return std::getenv("MX_TABLES") != nullptr; }
void load(const char* path, uint64_t base, const int32_t* slots, int layers, int experts, int homes);
bool stage(int layer, int expert, uint8_t* dst, uint64_t size);
void batch(int layer, const int* used, const int* indices, int count, uint8_t* dst, uint64_t stride, uint64_t size);
void expand(int layer, const int* ids, int count, const uint8_t** ptrs);
const uint8_t* handle(int layer, int expert);
bool compressed(const uint8_t* blob);
void group(const uint8_t* blob, int role, int g, uint8_t* dst);
} // namespace qtest
