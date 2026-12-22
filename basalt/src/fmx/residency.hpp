#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

// The archive decides arithmetic, including which rounding each expert
// uses. Physical placement is independent. A CPU1 packet can run directly
// on the GPU with the CPU's rounding and reduction tree.
namespace fastmx {
template<int Layers, int Experts>
struct CompactLayout {
    static constexpr int seats = 8;
    static constexpr int count = seats * Layers;
    // Fits ~99% of CPU1 spans in the 1214 row archive. Larger exceptions
    // keep their exact span on the host. One spare per bus, not per layer.
    static constexpr size_t stride = 17844224;
    static constexpr size_t card_bytes = (count + 1) * stride;
    static constexpr int total = Layers * Experts;
    std::array<int, count> owners{};
    std::array<bool, total> on_card{}, displaced{};
    size_t moved = 0, host_bytes = 0;

    // Keep host use within the original plan. Without the drafter we
    // can retain an extra 2.57 GiB of paired weights in VRAM. Fill the
    // compact part first, leaving the end of VRAM lendable for prefill.
    template<class Size>
    bool plan(const std::array<uint8_t, total>& kind, const int* rank, Size bytes,
              size_t warm, size_t paired_stride, bool plain) {
        if (!paired_stride) return false;
        std::vector<int> device, compact;
        size_t required = stride;
        for (int id = 0; id < total; ++id) {
            if (kind[id] == 0) {
                required += std::max(bytes(id), stride);
                if (bytes(id) <= stride) compact.push_back(id);
            } else if (kind[id] == 1 && bytes(id) <= paired_stride) {
                device.push_back(id);
            } else if (kind[id] == 2) {
                return false; // CPU2 does not have the CPU1 GPU product
            }
        }
        auto earlier = [&](int a, int b) { return rank[a] < rank[b]; };
        std::stable_sort(compact.begin(), compact.end(), earlier);
        int filled[Layers]{};
        for (int id : compact) {
            const int l = id / Experts;
            if (filled[l] == seats) continue;
            owners[l * seats + filled[l]++] = id;
            on_card[id] = true;
            required -= stride;
        }
        for (int n : filled) if (n != seats) return false;
        host_bytes = (required + 4095) & ~size_t(4095);
        if (host_bytes > warm) return false;
        moved = (warm - host_bytes) / paired_stride;
        // The extra allocation fits beside the remaining prompt and
        // dynamic vision workspaces at the 131,072-token serving ceiling.
        constexpr size_t extra = 2630ull << 20;
        if (plain) moved -= std::min(moved, extra / paired_stride);
        if (moved > device.size() || moved * paired_stride > card_bytes ||
            card_bytes - moved * paired_stride > (128ull << 20) + (plain ? extra : 0)) return false;
        std::stable_sort(device.begin(), device.end(), [&](int a, int b) { return earlier(b, a); });
        for (size_t i = 0; i < moved; ++i) displaced[device[i]] = true;
        return true;
    }

    // Only inactive slots can be replaced. A lead of two recent windows
    // pays for a round trip and prevents churn between near ties.
    int victim(int layer, int candidate, const bool* active, const double* scores) const {
        int slot = -1;
        for (int i = layer * seats; i < (layer + 1) * seats; ++i) {
            int old = owners[i];
            if (active[old % Experts]) continue;
            if (slot < 0 || scores[old] < scores[owners[slot]]) slot = i;
        }
        return slot >= 0 && scores[candidate] >= scores[owners[slot]] + 2 ? slot : -1;
    }
};
} // namespace fastmx
