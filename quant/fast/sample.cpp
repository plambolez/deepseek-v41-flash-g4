// Build a small rotating set for the CUDA test from a private G4 replay.
#include "../../basalt/src/fmx/gpu.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>

using namespace fastmx;
namespace fs = std::filesystem;
static void write_data(fs::path p, const void* data, size_t n) {
    std::ofstream out(p, std::ios::binary);
    out.write(static_cast<const char*>(data), n);
    out.close();
    require(out.good());
}

int main(int argc, char** argv) {
    if (argc != 6) throw std::runtime_error("sample replay.bin NEW_DIR width length bits");
    fs::path dir(argv[2]);
    require(fs::create_directory(dir));
    auto flag = std::getenv("FASTMX_MERGE_ZERO");
    bool merge = flag && !std::strcmp(flag, "1");
    require(!flag || merge || !std::strcmp(flag, "0"));
    Coder coder(std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), merge);
    if (merge) write_data(dir / "zeros-merged", "paired\n", 7);
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<uint8_t> native(bytes);
    auto read = [&](int i) {
        in.seekg((bytes + 20492) * i + 20492);
        require(bool(in.read(reinterpret_cast<char*>(native.data()), bytes)));
    };
    for (int i = 0; i < 12; i += 3) {
        read(i);
        coder.train(native.data());
    }
    coder.finish();
    write_data(dir / "tables.bin", &coder.tables, sizeof(Tables));
    size_t total = 0;
    for (int i = 0, k = 0; i < 12; ++i) {
        if (i % 3 == 0) continue;
        read(i);
        auto stream = coder.pack(native.data());
        gpu_verify(stream.data(), stream.size(), coder.tables, native.data(), merge);
        total += stream.size();
        write_data(dir / std::to_string(k++), stream.data(), stream.size());
    }
    std::cout << "verified " << total << " bytes " << double(total) / blocks / 32 << " bpw\n";
}
