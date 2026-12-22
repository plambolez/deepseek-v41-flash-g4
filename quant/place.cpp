// Rebalance the private tmpfs copy using first touch. Verify every byte
// before replacing each temporary file. The GCS source is read-only.
#include "c4n.hpp"
using namespace mx;
using namespace mx::c4n;

int main(int argc, char** argv) {
    if (argc != 2) throw std::runtime_error("place DIRECTORY");
    // On the first run nodes 0 and 1 held almost all the pages.
    for (int node : {3, 2, 1, 0})
        for (int l = node; l < layers; l += 4) {
            std::string path = layer_name(argv[1], l);
            std::string tmp = path + ".staging";
            if (!std::filesystem::is_regular_file(path) || std::filesystem::is_symlink(path))
                throw std::runtime_error("expected private layer file");
            Layer old(argv[1], l);
            int fd = open(tmp.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
            if (fd < 0 || ftruncate(fd, layer_bytes)) throw std::runtime_error("create temporary layer");
            void* mem = mmap(nullptr, layer_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (mem == MAP_FAILED) throw std::runtime_error("map temporary layer");
            constexpr size_t chunk = layer_bytes / 24;
            static_assert(chunk % 4096 == 0);
            int failed = 0;
#pragma omp parallel for num_threads(24) schedule(static) reduction(+ : failed)
            for (int i = 0; i < 24; ++i) {
                pin(24 * node + i);
                auto* p = static_cast<uint8_t*>(mem) + i * chunk;
                auto* src = old.data + i * chunk;
                std::memcpy(p, src, chunk);
                failed += std::memcmp(p, src, chunk) != 0;
            }
            auto before = pages(path), after = pages(tmp);
            munmap(mem, layer_bytes);
            if (failed || after[node] < layer_bytes / 4096 * 99 / 100)
                throw std::runtime_error("copy verification or NUMA placement failed");
            std::filesystem::rename(tmp, path);
            std::printf("{\"layer\":%d,\"before\":[%lld,%lld,%lld,%lld],\"after\":[%lld,%lld,%lld,%lld]}\n", l,
                        before[0], before[1], before[2], before[3], after[0], after[1], after[2], after[3]);
            std::fflush(stdout);
        }
}
