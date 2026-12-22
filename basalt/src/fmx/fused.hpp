#pragma once
#include "format.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace fastmx {
constexpr int max_entries = 36, max_columns = 8;
// One run of tokens routed to an expert, bounded by the largest fused column count.
// dst names the original (token, router rank) row, even across DMA tiles.
struct Group {
    const uint8_t* paired;
    int first, count;
    uint8_t token[max_columns], dst[max_columns];
};
struct Groups {
    Group expert[max_entries];
};

// A tile bounds distinct weights, not routed entries. Split repeated weights into runs and
// rebase scratch offsets at each launch, preserving the original input and destination rows.
template<class Submit>
void paired_plans(const uint8_t* const* src, const int* order, int count,
                  const int* start, const int* token, const int* row, Submit submit) {
    Groups plan{};
    int groups = 0, entries = 0;
    for (int k = 0; k < count; ++k) {
        const int i = order[k];
        int at = start ? start[i] : 0;
        const int end = start ? start[i + 1] : 1;
        if (end <= at) throw std::invalid_argument("empty fused group");
        while (at < end) {
            const int n = std::min(max_columns, end - at);
            if (entries + n > max_entries) {
                submit(plan, groups, entries);
                groups = entries = 0;
            }
            auto& g = plan.expert[groups++];
            g.paired = src[k];
            g.first = entries;
            g.count = n;
            for (int j = 0; j < n; ++j) {
                g.token[j] = start ? token[at + j] : 0;
                g.dst[j] = start ? row[at + j] : i;
            }
            entries += n;
            at += n;
        }
    }
    if (groups) submit(plan, groups, entries);
}

void init_dots(const Tables& tables);
void paired_dots(const Groups& plan, int groups, int entries, float limit, const void* xq,
                 void* scratch, float* rows, void* stream, void* down_ready = nullptr);
void compact_dots(const Groups& plan, int groups, int entries, int tokens, float limit,
                  const float* x, void* scratch, float* rows, void* stream);
}  // namespace fastmx
