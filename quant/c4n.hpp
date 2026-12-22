#pragma once
#include "native.hpp"
#include <sched.h>
#include <omp.h>
#include <fstream>
#include <sstream>
#include <cstring>

namespace mx::c4n {
// This probe targets the observed 192-vCPU C4N topology. Refuse a different
// numbering instead of reporting local/remote results on the wrong topology.
inline void pin(int rank) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(rank, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0 || sched_getcpu() != rank ||
        !std::filesystem::exists("/sys/devices/system/cpu/cpu" + std::to_string(rank) + "/node" +
                                 std::to_string((rank % 96) / 24)))
        throw std::runtime_error("expected four NUMA nodes with 24 cores and SMT siblings +96");
}

inline std::array<long long, 4> pages(const std::string& path) {
    std::ifstream maps("/proc/self/numa_maps");
    std::array<long long, 4> counts{};
    for (std::string line; std::getline(maps, line);) {
        if (line.find("file=" + path + " ") == std::string::npos) continue;
        std::istringstream words(line);
        for (std::string field; words >> field;) {
            if (field.size() > 3 && field[0] == 'N' && field[2] == '=')
                counts.at(field[1] - '0') += std::stoll(field.substr(3));
        }
    }
    return counts;
}
inline std::string layer_name(const std::string& root, int l) {
    return root + "/" + (l < 10 ? "0" : "") + std::to_string(l);
}
} // namespace mx::c4n
