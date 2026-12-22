#include "basalt/platform/range_socket.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cerrno>
#include <cstring>
#include <filesystem>

#if !defined(_WIN32)
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace basalt::platform {

bool range_endpoint(const std::string& path, std::string& endpoint, std::string& err) {
    endpoint.clear();
#if defined(_WIN32)
    const std::filesystem::path marker(to_wide_path(path + ".streaming"));
#else
    const std::filesystem::path marker(path + ".streaming");
#endif
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(marker, ec);
    if (status.type() == std::filesystem::file_type::not_found &&
        (!ec || ec == std::errc::no_such_file_or_directory || ec == std::errc::filename_too_long)) return true;
    if (ec || !std::filesystem::is_regular_file(status)) {
        err = "cannot validate streaming marker for " + path;
        return false;
    }
#if defined(_WIN32)
    err = "streamed files require a local Unix socket";
    return false;
#else
    const auto parent = marker.has_parent_path() ? marker.parent_path() : std::filesystem::path(".");
    struct stat st{};
    if (::stat(parent.c_str(), &st) || st.st_uid != ::geteuid() || (st.st_mode & 0077) != 0) {
        err = "streamed pack requires a private directory owned by the serving user";
        return false;
    }
    endpoint = path + ".sock";
    if (endpoint.size() >= sizeof(sockaddr_un::sun_path) || ::lstat(endpoint.c_str(), &st) ||
        !S_ISSOCK(st.st_mode) || st.st_uid != ::geteuid()) {
        err = "missing or invalid range socket for " + path;
        return false;
    }
    return true;
#endif
}

#if defined(_WIN32)
bool range_read(const std::string&, uint64_t, uint8_t*, uint64_t) { return false; }
bool range_plan(const std::string&, const std::vector<ResidentRange>&) { return false; }
PageSource range_pages(const std::string&, const ReadRequest*, size_t) { return PageSource::Failed; }
PageSource range_rows(const std::string&, const std::vector<uint32_t>&, const std::vector<uint32_t>&, uint8_t*) {
    return PageSource::Failed;
}
bool range_reserve(const std::string&, bool) { return false; }
#else
namespace {
struct Connection {
    int fd;
    ~Connection() { if (fd >= 0) ::close(fd); }

    bool open(const std::string& path, int seconds) const {
        sockaddr_un addr{};
        if (fd < 0 || path.size() >= sizeof(addr.sun_path)) return false;
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
        const timeval tx{10, 0}, rx{seconds, 0};
        return ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tx, sizeof(tx)) == 0 &&
               ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rx, sizeof(rx)) == 0 &&
               ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
    }

    bool send_all(const uint8_t* src, size_t bytes) const {
        while (bytes) {
            const ssize_t sent = ::send(fd, src, bytes, MSG_NOSIGNAL);
            if (sent < 0 && errno == EINTR) continue;
            if (sent <= 0) return false;
            src += sent;
            bytes -= (size_t) sent;
        }
        return true;
    }

    bool receive(uint8_t* dst, uint64_t bytes) const {
        while (bytes) {
            const ssize_t got = ::recv(fd, dst, (size_t) bytes, 0);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            dst += got;
            bytes -= (uint64_t) got;
        }
        return true;
    }
};

void append64(std::vector<uint8_t>& data, uint64_t value) {
    for (int i = 0; i < 8; ++i) data.push_back((uint8_t) (value >> (8 * i)));
}
}  // namespace

bool range_read(const std::string& endpoint, uint64_t offset, uint8_t* dst, uint64_t bytes) {
    Connection c{::socket(AF_UNIX, SOCK_STREAM, 0)};
    if (!c.open(endpoint, bytes ? 180 : 1520)) return false;
    std::vector<uint8_t> header;
    header.reserve(16);
    append64(header, offset);
    append64(header, bytes);
    uint8_t ok = 0;
    return c.send_all(header.data(), header.size()) && c.receive(&ok, 1) && ok == 1 && c.receive(dst, bytes);
}

bool range_plan(const std::string& endpoint, const std::vector<ResidentRange>& resident) {
    if (resident.empty() || resident.size() > 65536) return false;
    Connection c{::socket(AF_UNIX, SOCK_STREAM, 0)};
    if (!c.open(endpoint + ".ctl", 30)) return false;
    std::vector<uint8_t> data;
    data.reserve(16 + resident.size() * 16);
    append64(data, 1);
    append64(data, resident.size());
    for (const auto& range : resident) {
        append64(data, range.offset);
        append64(data, range.bytes);
    }
    uint8_t ok = 0;
    return c.send_all(data.data(), data.size()) && c.receive(&ok, 1) && ok == 1;
}

PageSource range_pages(const std::string& endpoint, const ReadRequest* pages, size_t count) {
    if (count == 0 || count > 1024) return PageSource::Failed;
    Connection c{::socket(AF_UNIX, SOCK_STREAM, 0)};
    if (!c.open(endpoint + ".ctl", 180)) return PageSource::Failed;
    std::vector<uint8_t> data;
    data.reserve(16 + count * 8);
    append64(data, 2);
    append64(data, count);
    for (size_t i = 0; i < count; ++i) {
        if (pages[i].length != 4096 || pages[i].offset % 4096) return PageSource::Failed;
        append64(data, pages[i].offset);
    }
    uint8_t status = 0;
    if (!c.send_all(data.data(), data.size()) || !c.receive(&status, 1)) return PageSource::Failed;
    if (status == 2) return PageSource::Local;
    if (status != 1) return PageSource::Failed;
    for (size_t i = 0; i < count; ++i)
        if (!c.receive(static_cast<uint8_t*>(pages[i].buffer), pages[i].length)) return PageSource::Failed;
    return PageSource::Supplied;
}

PageSource range_rows(const std::string& endpoint, const std::vector<uint32_t>& ids,
                      const std::vector<uint32_t>& hints, uint8_t* dst) {
    if (ids.empty() || ids.size() > 16384 || hints.size() > 1536) return PageSource::Failed;
    Connection c{::socket(AF_UNIX, SOCK_STREAM, 0)};
    if (!c.open(endpoint + ".ctl", 180)) return PageSource::Failed;
    std::vector<uint8_t> data;
    data.reserve(24 + (ids.size() + hints.size()) * 8);
    append64(data, hints.empty() ? 3 : 5);
    append64(data, ids.size());
    if (!hints.empty()) append64(data, hints.size());
    for (uint32_t id : ids) append64(data, id);
    for (uint32_t id : hints) append64(data, id);
    uint8_t status = 0;
    if (!c.send_all(data.data(), data.size()) || !c.receive(&status, 1)) return PageSource::Failed;
    if (status == 2) return PageSource::Local;
    if (status != 1 || !c.receive(dst, ids.size() * ENGRAM_ROW_BYTES)) return PageSource::Failed;
    return PageSource::Supplied;
}

bool range_reserve(const std::string& endpoint, bool active) {
    Connection c{::socket(AF_UNIX, SOCK_STREAM, 0)};
    if (!c.open(endpoint + ".ctl", 10)) return false;
    std::vector<uint8_t> data;
    append64(data, 4);
    append64(data, active);
    uint8_t status = 0;
    return c.send_all(data.data(), data.size()) && c.receive(&status, 1) && status == 1;
}
#endif

}  // namespace basalt::platform
