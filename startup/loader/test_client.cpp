#include "basalt/platform/range_socket.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) return 4;
    std::string endpoint, err;
    if (!basalt::platform::range_endpoint(argv[1], endpoint, err)) return 1;
    if (endpoint.empty()) return 2;
    std::vector<uint8_t> data(std::stoull(argv[3]));
    if (!basalt::platform::range_read(endpoint, std::stoull(argv[2]), data.data(), data.size())) return 3;
    if (!data.empty()) std::fwrite(data.data(), 1, data.size(), stdout);
}
