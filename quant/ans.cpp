#ifdef MX_VECTOR_ANS
#include "vector_ans.hpp"
#else
#include "ans.hpp"
#endif
#include "c4n.hpp"
using namespace mx;

struct Result {
    uint64_t bytes = 0, changed = 0, loss = 0;
    double enc = 0, dec = 0;
    void measure(const uint8_t* src, int n, const Model& model) {
        int length = Scales::rows * n / 32;
#ifdef MX_VECTOR_ANS
        VectorStream stream(length);
#else
        Stream stream(length);
#endif
        auto dst = std::make_unique_for_overwrite<uint8_t[]>(matrix_bytes);
        double t = omp_get_wtime();
        Scales scales(src, n);
        bytes = stream.encode(src, model, length) + scales.bytes();
        enc = omp_get_wtime() - t;
        t = omp_get_wtime();
#ifdef MX_VECTOR_ANS
        for (int j = 0; j < blocks / length; ++j)
            stream.decode(dst.get() + 17 * j * length, scales, model, length, j);
#else
        stream.decode(dst.get(), scales, model, length);
#endif
        dec = omp_get_wtime() - t;
        for (int i = 0; i < blocks; ++i, src += 17) {
            const auto* b = dst.get() + 17 * i;
            if (src[0] != b[0]) std::abort();
            const auto& table = model.table(src[0]);
            unsigned delta = 0;
            for (int j = 1; j <= 16; ++j) {
                int lo = src[j] & 15, hi = src[j] >> 4;
                if (b[j] != (table.map[lo] | table.map[hi] << 4)) std::abort();
                int a = values[lo] - values[b[j] & 15], c = values[hi] - values[b[j] >> 4];
                changed += (a != 0) + (c != 0);
                delta += a * a + c * c;
            }
            if (delta) loss += delta << (2 * (src[0] - 120) + 6);
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) throw std::runtime_error("ans DIRECTORY MODELS FIRST_QUAD QUADS [expert]");
    std::ifstream in(argv[2]);
    int first = std::stoi(argv[3]), end = first + std::stoi(argv[4]);
    if (first < 0 || first >= end || end > layers / 4) std::abort();
    if (!in) throw std::runtime_error("missing entropy tables");
    while (in >> std::ws && in.peek() != EOF) {
        Model model(in);
        for (int quad = first; quad < end; ++quad) {
            auto t = omp_get_wtime();
            std::unique_ptr<Layer> inputs[4];
            for (int j = 0; j < 4; ++j) inputs[j] = std::make_unique<Layer>(argv[1], 4 * quad + j);
            constexpr int per_layer = experts * 3;
            Result results[4][per_layer]{};
#pragma omp parallel
            {
                int id = omp_get_thread_num(), nt = omp_get_num_threads();
                if (nt != 96 && nt != 192) std::abort();
                c4n::pin(id);
                int node = (id % 96) / 24, local = id % 24 + (id / 96) * 24;
                for (int k = local; k < per_layer; k += nt / 4)
                    results[node][k].measure(inputs[node]->matrix(k / 3, k % 3), k % 3 == 2 ? F : N, model);
            }
            double elapsed = omp_get_wtime() - t;
            for (int j = 0; j < 4; ++j) {
                if (argc == 6) {
                    for (int e = 0; e < experts; ++e) {
                        auto* a = &results[j][3 * e];
                        std::printf("{\"layer\":%d,\"expert\":%d,\"mode\":\"%s\",\"matrices\":[", 4 * quad + j, e,
                                    model.label.c_str());
                        for (int k = 0; k < 3; ++k)
                            std::printf("%s[%llu,%llu,%llu]", k ? "," : "", (unsigned long long)a[k].bytes,
                                        (unsigned long long)a[k].loss, (unsigned long long)a[k].changed);
                        std::puts("]}");
                    }
                    continue;
                }
                double enc = 0, dec = 0;
                unsigned long long bytes = 0, held_loss = 0, loss = 0, changed = 0;
                for (int k = 0; k < per_layer; ++k) {
                    const auto& r = results[j][k];
                    enc += r.enc;
                    dec += r.dec;
                    bytes += (r.bytes + 255) & ~255ULL;
                    changed += r.changed;
                    loss += r.loss;
                    if (k >= 16 * 3) held_loss += r.loss;
                }
                std::printf("{\"layer\":%d,\"mode\":\"%s\",\"bytes\":%llu,\"loss\":%llu,\"held_loss\":%llu,"
                            "\"changed\":%llu,\"enc_thread_s\":%.6f,\"dec_thread_s\":%.6f,\"quad_s\":%.6f}\n",
                            4 * quad + j, model.label.c_str(), bytes, loss, held_loss, changed, enc, dec, elapsed);
            }
            std::fflush(stdout);
        }
    }
}
