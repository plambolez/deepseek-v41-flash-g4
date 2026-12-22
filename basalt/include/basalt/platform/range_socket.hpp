#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::platform {

// An adjacent .streaming marker makes this file's socket mandatory. Missing markers mean ordinary file I/O.
bool range_endpoint(const std::string& path, std::string& endpoint, std::string& err);

// One request per connection. A zero-byte request waits for the expert spill to be complete.
bool range_read(const std::string& endpoint, uint64_t offset, uint8_t* dst, uint64_t bytes);

struct ResidentRange {
    uint64_t offset, bytes;
};
// Send the final resident reads once, before the loader starts. The guest stages their complement.
bool range_plan(const std::string& endpoint, const std::vector<ResidentRange>& resident);

struct ReadRequest;
// While the table is incomplete, fetch an entire batch through the guest. Local is permanent.
enum class PageSource { Supplied, Local, Failed };
PageSource range_pages(const std::string& endpoint, const ReadRequest* pages, size_t count);
// The 1214 guest can supply exact rows from its verified cache while the file is filling.
inline constexpr size_t ENGRAM_ROW_BYTES = 264;
PageSource range_rows(const std::string& endpoint, const std::vector<uint32_t>& ids,
                      const std::vector<uint32_t>& hints, uint8_t* dst);
bool range_reserve(const std::string& endpoint, bool active);

}  // namespace basalt::platform
