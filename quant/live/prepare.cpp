// Recreate the C4N shards on disposable G4 scratch. Keep only the GPU
// experts in a new sparse copy of part 1. Never alter the reference pair.
#include "archive_layout.hpp"
#include <omp.h>
#include <sys/stat.h>
using namespace trial;
namespace fs = std::filesystem;
constexpr uint64_t base = 14680064;
constexpr uint64_t end = base + layer_bytes * layers;

static void save(int fd, const uint8_t* src, size_t n, uint64_t offset) {
    while (n) {
        ssize_t written = pwrite(fd, src, n, offset);
        if (written <= 0) std::abort();
        n -= written;
        src += written;
        offset += written;
    }
}

int main(int argc, char** argv) {
    if (argc != 6) throw std::runtime_error("prepare SRC PROFILE TABLES OUT exact|zero");
    std::string mode(argv[5]);
    if (mode != "exact" && mode != "zero") std::abort();
    auto model = read_model(argv[3], mode == "zero");
    fs::path src = fs::canonical(argv[1]), out = argv[4];
    auto file = [](int i) { return "DeepSeek-V4.1-Flash-1214-0" + std::to_string(i) + ".basalt"; };
    if (!fs::exists(src / "complete") || fs::file_size(src / file(1)) != end + 1293) std::abort();
    umask(0077);
    if (!fs::create_directory(out)) throw std::runtime_error("need a fresh output directory");
    std::ifstream in(argv[2], std::ios::binary);
    uint32_t header[5];
    if (!in.read((char*)header, sizeof(header)) || header[0] != 1 || header[1] != layers || header[2] != experts ||
        header[3] != num || header[4] != num)
        std::abort();
    bool seen[num]{}, gpu[num]{};
    int ranks[layers]{};
    for (int k = 0; k < num; ++k) {
        uint16_t pair[2];
        if (!in.read((char*)pair, 4) || pair[0] >= layers || pair[1] >= experts) std::abort();
        int id = pair[0] * experts + pair[1];
        if (seen[id]) std::abort();
        seen[id] = true;
        gpu[id] = ranks[pair[0]]++ < 114;
    }
    int fd = open((src / file(1)).c_str(), O_RDONLY);
    int hot = open((out / file(1)).c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0 || hot < 0) std::abort();
    auto* all = static_cast<const uint8_t*>(mmap(nullptr, end + 1293, PROT_READ, MAP_PRIVATE, fd, 0));
    if (all == MAP_FAILED) std::abort();
    save(hot, all, base, 0);
    save(hot, all + end, 1293, end);
    double start = omp_get_wtime();
    for (int l = 0; l < layers; ++l) {
        uint64_t offset = base + layer_bytes * l;
        auto data = std::make_unique<Encoded[]>(count_m);
        Shard shard;
#pragma omp parallel for num_threads(24) schedule(dynamic)
        for (int e = 0; e < experts; ++e) {
            uint64_t pos = offset + blob * e;
            if (gpu[l * experts + e]) {
                save(hot, all + pos, blob, pos);
                continue;
            }
            for (int m = 0; m < 3; ++m) {
                int i = 3 * e + m;
                auto* p = all + pos + m * matrix_bytes;
                data[i].build(p, m, model);
                data[i].verify(p, model, m);
                shard.offsets[i + 1] = aligned(data[i].bytes.size());
            }
        }
        auto path = out / ((l < 10 ? "0" : "") + std::to_string(l));
        shard.create(path.string() + ".part");
#pragma omp parallel for num_threads(12) schedule(static)
        for (int k = 0; k < count_m; ++k) {
            auto& w = data[k].bytes;
            if (!w.empty()) std::memcpy(shard.addr + shard.offsets[k], w.data(), w.size());
        }
        if (munmap(shard.addr, shard.offsets[count_m])) std::abort();
        fs::rename(path.string() + ".part", path);
        madvise((void*)(all + offset), layer_bytes, MADV_DONTNEED);
        posix_fadvise(fd, offset, layer_bytes, POSIX_FADV_DONTNEED);
        std::printf("{\"layer\":%d,\"bytes\":%llu,\"elapsed_s\":%.5f}\n", l,
                    (unsigned long long)shard.offsets[count_m], omp_get_wtime() - start);
        std::fflush(stdout);
    }
    if (fsync(hot) || close(hot) || munmap((void*)all, end + 1293) || close(fd)) std::abort();
    fs::create_symlink(src / file(2), out / file(2));
}
