#pragma once
#include "fmx_read.hpp"
#include <array>
#include <fstream>
#include <future>
#include <omp.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace fmx_stream {
constexpr int layers = 40, total = layers * 384;
struct Archive {
    std::array<uint8_t, total> kinds{};
    std::vector<ds41::download::Source> objects;
    uint64_t generation = 0, stride = 0, ram = 0, device = 0;
    double begin = omp_get_wtime();
    std::future<void> loading;

    void open(const std::string& dir) {
        std::ifstream in(dir + "/sources"), map(dir + "/placement", std::ios::binary);
        if (!(in >> generation >> stride >> ram >> device) || !generation ||
            !map.read(reinterpret_cast<char*>(kinds.data()), kinds.size()) || map.peek() != EOF)
            throw std::invalid_argument("invalid FMX1 archive descriptor");
        objects = fmx_read::sources(in, 2 * layers + 1);
    }
    size_t shard_size(const char* tier, int layer) const {
        return objects.at((std::strcmp(tier, "gpu") == 0 ? layers : 0) + layer).size;
    }
};

// The supervisor owns the private socket. Credentials never enter the
// manifest, process arguments, environment or logs. All words are LE64.
class Channel {
    int fd = -1;
public:
    ~Channel() { if (fd >= 0) close(fd); }
    void send_words(std::initializer_list<uint64_t> words) {
        ssize_t bytes = words.size() * sizeof(uint64_t);
        if (send(fd, words.begin(), bytes, MSG_NOSIGNAL) != bytes)
            throw std::runtime_error("FMX1 supervisor send failed");
    }
    void connect_to(const std::string& path, Archive& archive, bool oracle) {
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        const timeval timeout{30, 0};
        if (fd < 0 || path.size() >= sizeof(addr.sun_path) ||
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)))
            throw std::runtime_error("invalid FMX1 channel");
        std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)))
            throw std::runtime_error("missing FMX1 supervisor");
        send_words({archive.generation, archive.stride, archive.ram, archive.device, oracle});
        uint64_t size = 0;
        if (recv(fd, &size, sizeof(size), MSG_WAITALL) != sizeof(size) || !size || size > 16384)
            throw std::runtime_error("FMX1 plan refused");
        std::string auth(size, '\0');
        if (recv(fd, auth.data(), size, MSG_WAITALL) != ssize_t(size))
            throw std::runtime_error("incomplete FMX1 credential");
        for (auto& obj : archive.objects) obj.token = auth;
    }
};
} // namespace fmx_stream
