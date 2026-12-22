#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#include <strings.h>

#ifdef DS41_GRPC
#include "google/cloud/storage/client.h"
#include "google/cloud/storage/grpc_plugin.h"
#else
#include <curl/curl.h>
#endif

namespace ds41::download {
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
struct Range {
    int64_t offset, bytes, dst;
    double begin = 0, headers = 0, first = 0, end = 0;
    double connected = 0, secure = 0;
};
struct Source {
    std::string url, token, bucket, object;
    int64_t generation = 0, size = 0;
    bool system_ca_dir = false;
    std::string etag;
};
inline double elapsed(Clock::time_point epoch) { return Seconds(Clock::now() - epoch).count(); }

// A Reader belongs to one worker. Callers own the destination and publish it
// only on successful return. A failed transfer can leave a partial prefix.
struct Failure : std::runtime_error {
    int status;
    explicit Failure(int code) : std::runtime_error("range transfer failed"), status(code) {}
};

inline void check(const Source& source, const Range& r, char* dst) {
    if (!dst || r.offset < 0 || r.bytes <= 0 || source.size <= 0 || r.offset > source.size - r.bytes)
        throw std::invalid_argument("invalid source range");
}

#ifdef DS41_GRPC
namespace gcs = google::cloud::storage;
inline gcs::Client grpc_client() {
    static auto shared = gcs::MakeGrpcClient(
        google::cloud::Options{}.set<google::cloud::storage_experimental::EnableGrpcMetricsOption>(false));
    return shared;
}

struct Reader {
    Source source;
    gcs::Client client;
    explicit Reader(const Source& s) : source(s), client(grpc_client()) {
        if (s.bucket.empty() || s.object.empty() || s.generation <= 0)
            throw std::invalid_argument("expected GCS object and generation");
    }

    void read(Range& r, char* dst, Clock::time_point epoch) {
        check(source, r, dst);
        auto body = client.ReadObject(source.bucket, source.object, gcs::Generation(source.generation),
                                      gcs::ReadRange(r.offset, r.offset + r.bytes));
        if (!body.get(*dst)) throw Failure(0);
        r.first = elapsed(epoch);
        if (r.bytes > 1) {
            body.read(dst + 1, r.bytes - 1);
            if (body.gcount() != r.bytes - 1) throw Failure(0);
        }
        if (body.peek() != std::char_traits<char>::eof() || !body.status().ok())
            throw Failure(0);
    }
};
#else
struct Sink {
    Range& range;
    Clock::time_point epoch;
    char* dst;
    std::string expected;
    const std::string& etag;
    size_t written = 0;
    bool matched = false;
    bool etag_seen = false;
};

inline size_t header(char* data, size_t size, size_t count, void* ctx) {
    auto& sink = *static_cast<Sink*>(ctx);
    std::string_view line(data, size * count);
    if (line.substr(0, 5) == "HTTP/") sink.matched = sink.etag_seen = false;
    if (line == "\r\n" && sink.matched && !sink.written) sink.range.headers = elapsed(sink.epoch);
    auto key = line.substr(0, line.find(':'));
    auto is = [](std::string_view a, std::string_view b) {
        return a.size() == b.size() && strncasecmp(a.data(), b.data(), a.size()) == 0;
    };
    if (key.size() < line.size()) {
        line.remove_prefix(key.size() + 1);
        auto start = line.find_first_not_of(" \t");
        if (start != line.npos) line.remove_prefix(start);
        line = line.substr(0, line.find_last_not_of(" \t\r\n") + 1);
        if (is(key, "Content-Range")) {
            if (sink.matched || line != sink.expected) return 0;
            sink.matched = true;
        }
        if (is(key, "Content-Encoding") && !is(line, "identity")) return 0;
        if (is(key, "ETag") && !sink.etag.empty()) {
            if (sink.etag_seen || line != sink.etag) return 0;
            sink.etag_seen = true;
        }
    }
    return size * count;
}

inline size_t write_data(char* data, size_t size, size_t count, void* ctx) {
    auto& sink = *static_cast<Sink*>(ctx);
    const size_t n = size * count;
    if (!sink.matched || n > static_cast<size_t>(sink.range.bytes) - sink.written) return 0;
    if (sink.written == 0) sink.range.first = elapsed(sink.epoch);
    std::memcpy(sink.dst + sink.written, data, n);
    sink.written += n;
    return n;
}

struct Reader {
    Source source;
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers{nullptr, curl_slist_free_all};
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle{nullptr, curl_easy_cleanup};

    void add_header(const std::string& value) {
        auto* list = curl_slist_append(headers.get(), value.c_str());
        if (!list) throw std::bad_alloc();
        headers.release();
        headers.reset(list);
    }

    template<class T> void option(CURLoption name, T value) {
        if (curl_easy_setopt(handle.get(), name, value) != CURLE_OK)
            throw std::runtime_error("curl option failed");
    }

    explicit Reader(const Source& s) : source(s) {
        static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (initialized != CURLE_OK) throw std::runtime_error("curl setup failed");
        handle.reset(curl_easy_init());
        if (!handle) throw std::runtime_error("curl initialization failed");
        auto valid = [](const std::string& value) {
            return value.find_first_of("\r\n\0", 0, 3) == std::string::npos;
        };
        if (!valid(s.url) || !valid(s.token) || !valid(s.etag) ||
            (s.url.rfind("https://", 0) != 0 && s.url.rfind("http://", 0) != 0))
            throw std::invalid_argument("invalid HTTP source");
        if (!s.token.empty()) {
            if (s.url.rfind("https://storage.googleapis.com/", 0) != 0)
                throw std::runtime_error("invalid credential destination");
            add_header("Authorization: Bearer " + s.token);
        }
        add_header("Accept-Encoding: identity");
        if (!s.etag.empty()) add_header("If-Match: " + s.etag);
        option(CURLOPT_HTTPHEADER, headers.get());
        option(CURLOPT_URL, s.url.c_str());
        option(CURLOPT_HTTP_VERSION, static_cast<long>(CURL_HTTP_VERSION_1_1));
        if (s.system_ca_dir) {
            // On Ubuntu/OpenSSL, look up issuers in the hashed system directory.
            // Avoid eagerly parsing the entire CA bundle for every new handle.
            option(CURLOPT_SSL_VERIFYPEER, 1L);
            option(CURLOPT_SSL_VERIFYHOST, 2L);
            option(CURLOPT_CAPATH, "/etc/ssl/certs");
            option(CURLOPT_CAINFO, static_cast<const char*>(nullptr));
        }
        option(CURLOPT_NOSIGNAL, 1L);
        option(CURLOPT_FAILONERROR, 1L);
        option(CURLOPT_CONNECTTIMEOUT, 10L);
        option(CURLOPT_TIMEOUT, 120L);
        option(CURLOPT_BUFFERSIZE, 256L * 1024);
        option(CURLOPT_HEADERFUNCTION, header);
        option(CURLOPT_WRITEFUNCTION, write_data);
    }

    void read(Range& r, char* dst, Clock::time_point epoch) {
        check(source, r, dst);
        const auto bounds = std::to_string(r.offset) + "-" + std::to_string(r.offset + r.bytes - 1);
        Sink sink{r, epoch, dst, "bytes " + bounds + "/" + std::to_string(source.size), source.etag};
        option(CURLOPT_RANGE, bounds.c_str());
        option(CURLOPT_HEADERDATA, &sink);
        option(CURLOPT_WRITEDATA, &sink);
        long status = 0;
        auto result = curl_easy_perform(handle.get());
        if (curl_easy_getinfo(handle.get(), CURLINFO_RESPONSE_CODE, &status) != CURLE_OK) throw Failure(0);
        if (status != 206) throw Failure(static_cast<int>(status));
        if (!source.etag.empty() && !sink.etag_seen) throw Failure(206);
        if (result != CURLE_OK || sink.written != static_cast<size_t>(r.bytes))
            throw Failure(result == CURLE_WRITE_ERROR ? 206 : 0);
        long opened = 0;
        if (curl_easy_getinfo(handle.get(), CURLINFO_NUM_CONNECTS, &opened) != CURLE_OK)
            throw std::runtime_error("connection count unavailable");
        if (opened && (curl_easy_getinfo(handle.get(), CURLINFO_CONNECT_TIME, &r.connected) != CURLE_OK ||
                       curl_easy_getinfo(handle.get(), CURLINFO_APPCONNECT_TIME, &r.secure) != CURLE_OK))
            throw std::runtime_error("connection timings unavailable");
    }
};
#endif

inline Range read_into(Reader& reader, int64_t offset, char* dst, int64_t bytes) {
    Range r{offset, bytes, 0};
    const auto epoch = Clock::now();
    reader.read(r, dst, epoch);
    r.end = elapsed(epoch);
    return r;
}

}  // namespace ds41::download
