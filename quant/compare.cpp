// Compare the palette selection stage only. Each run reads four real layers
// and writes one tag per block. Timing excludes output checks and thread setup.
#include "c4n.hpp"
#include "search.hpp"
#include <memory>
#include <numeric>
using namespace mx;
using namespace mx::search;
using namespace mx::c4n;

int main(int argc, char** argv) {
    if (argc != 3) throw std::runtime_error("compare DIRECTORY BOOKS");
    enable_amx();
    Dictionary d(argv[2]);
    Search search(d);
    std::array<std::unique_ptr<Layer>, 4> input;
    for (int j = 0; j < 4; ++j) input[j] = std::make_unique<Layer>(argv[1], j * 13);
    constexpr int per_layer = experts * 3;
    constexpr size_t length = 4LL * per_layer * blocks;
    auto ref = std::make_unique_for_overwrite<uint8_t[]>(length);
    auto out = std::make_unique_for_overwrite<uint8_t[]>(length);
    const char* names[] = {"reference", "vnni", "amx"};
    for (int threads : {96, 192}) {
// Each worker owns a contiguous part of one layer. Remap its input
// to the opposite socket for the remote runs, keeping output local.
#pragma omp parallel num_threads(threads)
        {
            if (omp_get_num_threads() != threads) std::abort();
            int id = omp_get_thread_num();
            pin(id);
            int node = (id % 96) / 24, local = id % 24 + (id / 96) * 24;
            int n = per_layer / (threads / 4), begin = local * n;
            size_t pos = size_t(node * per_layer + begin) * blocks;
            auto p = input[node]->data + int64_t(begin) * matrix_bytes;
            search.select<reference>(p, ref.get() + pos, n * blocks);
            std::memset(out.get() + pos, 0, n * blocks);
            start_tiles();
#pragma omp barrier
            for (int rep = -1; rep < 4; ++rep)
                for (int j = 0; j < 6; ++j) {
                    int test = (rep % 2 ? 5 - j : j);
                    int mode = test % 3, source = test >= 3 ? node ^ 2 : node;
                    size_t checkpos = size_t(source * per_layer + begin) * blocks;
                    auto src = input[source]->data + int64_t(begin) * matrix_bytes;
#pragma omp barrier
                    double t = omp_get_wtime();
#pragma omp barrier
                    if (mode == amx) search.select<amx>(src, out.get() + pos, n * blocks);
                    if (mode == vnni) search.select<vnni>(src, out.get() + pos, n * blocks);
                    if (mode == reference) search.select<reference>(src, out.get() + pos, n * blocks);
#pragma omp barrier
                    double s = omp_get_wtime() - t;
                    if (std::memcmp(out.get() + pos, ref.get() + checkpos, n * blocks)) {
                        std::fprintf(stderr, "tag mismatch for %s worker %d\n", names[mode], id);
                        std::abort();
                    }
#pragma omp barrier
                    if (!id && rep >= 0) {
                        std::printf("{\"threads\":%d,\"rep\":%d,\"kernel\":\"%s\",\"local\":%s,\"s\":%.6f}\n",
                                    threads, rep, names[mode], source == node ? "true" : "false", s);
                        std::fflush(stdout);
                    }
                }
            _tile_release();
        }
    }
}
