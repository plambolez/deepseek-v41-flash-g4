#include "../../basalt/src/fmx/device.hpp"
#include "../../basalt/src/fmx/gpu.hpp"
#include "../../basalt/src/fmx/host.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <iostream>

using namespace fastmx;
static void check(cudaError_t v) {
    if (v != cudaSuccess) throw std::runtime_error(cudaGetErrorString(v));
}
int main(int argc, char** argv) {
    bool verify = argc == 4 && std::string(argv[3]) == "--check";
    bool compact = argc == 4 && std::string(argv[3]) == "--compact";
    bool tiled = argc == 4 && std::string(argv[3]) == "--tiled";
    if (argc != 3 && !verify && !tiled && !compact)
        throw std::runtime_error("bench replay.bin SAMPLE_DIR [--check|--tiled|--compact]");
    std::ifstream replay(argv[1], std::ios::binary);
    gpu_init(argv[2]);
    bool merge = std::ifstream(std::string(argv[2]) + "/zeros-merged").good();
    Tables t;
    std::ifstream tables(std::string(argv[2]) + "/tables.bin", std::ios::binary);
    require(bool(tables.read(reinterpret_cast<char*>(&t), sizeof(t))));
    uint8_t* src[8];
    uint8_t* dst;
    check(cudaMalloc(&dst, 8 * bytes));
    std::vector<uint8_t> expected(8 * bytes), actual(8 * bytes);
    for (int i = 0; i < 8; ++i) {
        replay.seekg((bytes + 20492) * (1 + i + i / 2) + 20492);
        require(bool(replay.read(reinterpret_cast<char*>(expected.data() + bytes * i), bytes)));
        if (compact) {
            auto b = host_pack(expected.data() + bytes * i);
            require(host_valid(b.data(), b.size()));
            check(cudaMalloc(&src[i], b.size()));
            check(cudaMemcpy(src[i], b.data(), b.size(), cudaMemcpyHostToDevice));
            continue;
        }
        if (merge)
            for (unsigned j = bytes * i; j < bytes * (i + 1); j += 17)
                for (int k = 1; k <= 16; ++k)
                    expected[j + k] = canonical(expected[j + k]);
        std::string file = std::string(argv[2]) + "/" + std::to_string(i);
        std::ifstream in(file, std::ios::ate | std::ios::binary);
        require(bool(in));
        std::vector<uint8_t> v(in.tellg());
        in.seekg(0);
        require(bool(in.read(reinterpret_cast<char*>(v.data()), v.size())) && gpu_valid(v.data(), v.size()));
        gpu_verify(v.data(), v.size(), t, expected.data() + bytes * i);
        Header h;
        std::memcpy(&h, v.data(), sizeof(h));
        // Cold DMA excludes alignment padding. Match its true source
        // extent, including under compute-sanitizer.
        check(cudaMalloc(&src[i], h.end));
        check(cudaMemcpy(src[i], v.data(), h.end, cudaMemcpyHostToDevice));
    }
    for (int n : {1, 6, 8}) {
        check(cudaMemset(dst, 0xa5, actual.size()));
        if (compact) compact_unpack(src, dst, n, nullptr);
        else gpu_unpack(src, dst, n, nullptr);
        check(cudaMemcpy(actual.data(), dst, actual.size(), cudaMemcpyDeviceToHost));
        for (unsigned j = 0; j < actual.size(); ++j) {
            const int ref = j < n * bytes ? expected[j] : 0xa5;
            if (actual[j] != ref) {
                std::cerr << "batch " << n << " mismatch " << j << " got " << int(actual[j]) << " expected " << ref << "\n";
                return 1;
            }
        }
    }
    if (verify || compact) {
        for (auto p : src) check(cudaFree(p));
        check(cudaFree(dst));
        std::puts("native byte comparison and tail guards passed for batches 1, 6 and 8");
        return 0;
    }
    constexpr int repeat = 96;
    cudaEvent_t ev[repeat + 1];
    for (auto& e : ev)
        check(cudaEventCreate(&e));
    for (int n = 1; n <= (tiled ? 8 : 6); ++n) {
        for (int i = -16; i < repeat; ++i) {
            uint8_t* ptr[8];
            for (int j = 0; j < n; ++j)
                ptr[j] = src[((i + 16) * n + j) % 8];
            if (i >= 0) check(cudaEventRecord(ev[i]));
            gpu_unpack(ptr, dst, n, nullptr);
        }
        check(cudaEventRecord(ev[repeat]));
        check(cudaDeviceSynchronize());
        float ms[repeat];
        for (int i = 0; i < repeat; ++i)
            check(cudaEventElapsedTime(ms + i, ev[i], ev[i + 1]));
        std::sort(ms, ms + repeat);
        float mid = ms[repeat / 2];
        std::printf("%s %d %.3f %.3f %.2f\n", argv[2], n, mid * 1000, ms[repeat * 95 / 100] * 1000,
                    n * bytes / (mid * 1e6));
        std::fflush(stdout);
    }
    for (auto p : src)
        check(cudaFree(p));
    check(cudaFree(dst));
    for (auto e : ev)
        check(cudaEventDestroy(e));
}
