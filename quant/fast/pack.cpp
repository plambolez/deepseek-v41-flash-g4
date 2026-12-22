// Offline archive builder for the pinned 1214 checkpoint. A C4N uses verified
// tmpfs layers, the G4 can independently regenerate an archive from part 1.
#include "source.hpp"
#include "zero_signs.hpp"

static void write_file(fs::path path, const void* src, size_t n) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(src), n);
    out.close();
    require(out.good());
}

using Blobs = std::array<std::vector<uint8_t>, experts>;
static uint64_t shard(fs::path path, const Blobs& data, const std::array<uint8_t, experts>& row, bool gpu) {
    std::array<uint64_t, 512> at{4096};
    for (int e = 0; e < experts; ++e)
        at[e + 1] = at[e] + ((row[e] == 1) == gpu ? (data[e].size() + 255) & ~size_t(255) : 0);
    uint64_t size = at[experts];
    auto tmp = path.string() + ".part";
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    require(fd >= 0 && ftruncate(fd, size) == 0);
    require(pwrite(fd, at.data(), 4096, 0) == 4096);
#pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < experts; ++e) {
        if ((row[e] == 1) != gpu) continue;
        size_t pos = 0;
        while (pos < data[e].size()) {
            auto n = pwrite(fd, data[e].data() + pos, data[e].size() - pos, at[e] + pos);
            require(n > 0);
            pos += n;
        }
    }
    require(close(fd) == 0);
    fs::rename(tmp, path);
    return size;
}

int main(int argc, char** argv) {
    if (argc != 8 && argc != 9)
        throw std::runtime_error("pack SOURCE NEW_DIR PROFILE HOMES WIDTH LENGTH BITS [layer_count]");
    fs::path input(argv[1]), target(argv[2]);
    auto gpu = placement(argv[3], std::stoi(argv[4]));
    auto flag = std::getenv("FASTMX_MERGE_ZERO");
    bool merge = flag && !std::strcmp(flag, "1");
    require(!flag || merge || !std::strcmp(flag, "0"));
    Coder coder(std::stoi(argv[5]), std::stoi(argv[6]), std::stoi(argv[7]), merge);
    if (merge) std::puts("normalizing signed zeros on the entropy-coded tiers");
    int count = argc == 9 ? std::stoi(argv[8]) : layers;
    require(count > 0 && count <= layers && fs::create_directory(target));
    for (auto sub : {"cpu", "gpu"})
        fs::create_directory(target / sub);
    auto begin = omp_get_wtime();
    fit(coder, input, count);
    write_file(target / "tables.bin", &coder.tables, sizeof(Tables));
    if (merge) write_file(target / "zeros-merged", "paired\n", 7);
    // Optionally link CPU shards from a trusted same-placement archive of the
    // same input. Only the GPU representation changes for this comparison.
    const char* same_host = std::getenv("FASTMX_REUSE_HOST");
    const char* same_device = std::getenv("FASTMX_REUSE_GPU");
    require(!same_host || !same_device);
    // Keep an exact offline inverse for the row archive, even though
    // both signs of zero have identical integer products on the guest.
    const bool preserve = merge && coder.tables.length == row::gu;
    std::ofstream signs;
    if (preserve) {
        require(!same_host && !same_device);
        signs.exceptions(std::ios::badbit | std::ios::failbit);
        signs.open(target / "zero-signs.bin", std::ios::binary);
        signs.write(zero_signs::magic, sizeof(zero_signs::magic) - 1);
    }
    if (same_host || same_device) {
        fs::path from = same_host ? same_host : same_device;
        require(fs::is_regular_file(from / "complete"));
        if (same_device) {
            Tables t;
            std::ifstream in(from / "tables.bin", std::ios::binary);
            require(bool(in.read(reinterpret_cast<char*>(&t), sizeof(t))));
            require(!std::memcmp(&t, &coder.tables, sizeof(t)) && fs::exists(from / "zeros-merged") == merge);
        }
    }
    std::printf("trained %.4f\n", omp_get_wtime() - begin);
    std::fflush(stdout);
    uint64_t host = 0, device = 0;
    for (int l = 0; l < count; ++l) {
        Input layer(input, l);
        Blobs data, zero;
        auto t = omp_get_wtime();
#pragma omp parallel
        {
            std::vector<uint8_t> native(bytes);
#pragma omp for schedule(dynamic)
            for (int i = 0; i < experts; ++i) {
                // Mix the two paths so late host jobs do not wait on a GPU tail.
                int e = i * 73 % experts;
                if (same_host && gpu[l][e] != 1) continue;
                if (same_device && gpu[l][e] == 1) continue;
                auto p = layer[e];
                auto& b = data[e];
                if (gpu[l][e] == 1 || gpu[l][e] == 3) {
                    b = coder.pack(p);
                    if (preserve) {
                        zero[e] = zero_signs::encode(p, native.data());
                        gpu_verify(b.data(), b.size(), coder.tables, native.data());
                        zero_signs::restore(native.data(), zero[e]);
                        require(!std::memcmp(native.data(), p, bytes));
                    } else gpu_verify(b.data(), b.size(), coder.tables, p, merge);
                } else {
                    b = gpu[l][e] == 2 ? host_pack_dense(p) : host_pack(p);
                    require(host_valid(b.data(), b.size()));
                    host_unpack(b.data(), native.data());
                    require(!std::memcmp(native.data(), p, bytes));
                }
            }
        }
        auto done = omp_get_wtime();
        auto emit = [&](bool device) {
            const char* kind = device ? "gpu" : "cpu";
            auto dest = target / kind / name(l);
            const char* from = device ? same_device : same_host;
            if (!from) return shard(dest, data, gpu[l], device);
            auto path = fs::path(from) / kind / name(l);
            std::ifstream in(path, std::ios::binary);
            std::array<uint64_t, 385> offsets;
            require(bool(in.read(reinterpret_cast<char*>(offsets.data()), sizeof(offsets))));
            for (int i = 0; i < experts; ++i) {
                require(device || gpu[l][i] <= 1);
                require((offsets[i + 1] != offsets[i]) == ((gpu[l][i] == 1) == device));
            }
            fs::create_hard_link(path, dest);
            return uint64_t(fs::file_size(dest));
        };
        auto a = emit(false), b = emit(true);
        if (preserve) {
            for (const auto& entry : zero) {
                const uint32_t size = entry.size();
                signs.write(reinterpret_cast<const char*>(&size), sizeof(size));
                if (size) signs.write(reinterpret_cast<const char*>(entry.data()), size);
            }
        }
        host += a;
        device += b;
        std::printf("layer %d %llu %llu pack_verify %.4f write %.4f elapsed %.4f\n", l, (unsigned long long)a,
                    (unsigned long long)b, done - t, omp_get_wtime() - done, omp_get_wtime() - begin);
        std::fflush(stdout);
    }
    std::printf("complete %d host %.6f gpu %.6f elapsed %.4f\n", count * experts, double(host) / (1ull << 30),
                double(device) / (1ull << 30), omp_get_wtime() - begin);
    if (preserve) {
        signs.close();
        std::printf("bit-exact round trip, offline zero sign bytes %llu\n",
                    (unsigned long long)fs::file_size(target / "zero-signs.bin"));
    }
    if (count == layers) write_file(target / "complete", "FMX1\n", 5);
}
