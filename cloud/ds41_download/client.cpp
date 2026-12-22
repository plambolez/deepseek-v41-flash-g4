// Small ABI for ctypes. C++ users can include transport.hpp directly.
#include "transport.hpp"

extern "C" __attribute__((visibility("default")))
int ds41_read_v1(const char* url, const char* token, const char* etag,
                 const char* bucket, const char* object, int64_t generation, int64_t size,
                 int system_ca_dir, int64_t offset, char* dst, int64_t bytes, double* wait) noexcept {
    using namespace ds41::download;
    // Keep connections for the lifetime of the calling worker. Recreate
    // handles on a credential change and never share one across threads.
    static thread_local std::unique_ptr<Reader> reader;
    try {
        if (!reader || reader->source.url != url || reader->source.token != token ||
            reader->source.etag != etag || reader->source.size != size ||
            reader->source.object != object || reader->source.bucket != bucket ||
            reader->source.generation != generation || reader->source.system_ca_dir != bool(system_ca_dir)) {
            reader = std::make_unique<Reader>(Source{url, token, bucket, object, generation,
                                                     size, bool(system_ca_dir), etag});
        }
        auto r = read_into(*reader, offset, dst, bytes);
        *wait = r.headers ? r.headers : r.first;
        return 0;
    } catch (const Failure& error) {
        reader.reset();
        return error.status == 0 ? -1 : error.status;
    } catch (...) {
        reader.reset();
        return -2;
    }
}
