#include "../books.hpp"
#include "../c4n.hpp"
#include <memory>
#include <numeric>
using namespace mx;
struct Row {
    int layer, ids[6];
    float x[N];
};
struct Sensitivity {
    // Layer-local diagonal of the input second moment. Only the choice
    // of 3-bit palette changes. Nothing new is stored at inference.
    double square[N]{};
    unsigned gain[N]{};
    void add(const Row& r) {
        for (int j = 0; j < N; ++j) square[j] += double(r.x[j]) * r.x[j];
    }
    void normalize() {
        double mean = std::accumulate(square, square + N, 0.) / N;
        if (!std::isfinite(mean) || mean <= 0) std::abort();
        for (int j = 0; j < N; ++j) gain[j] = std::min(1024., std::round(32 * square[j] / mean));
    }
};
struct Score {
    double energy = 0, loss[4]{};
    void eval(const Dictionary& d, const Sensitivity& a, const Row& row, const uint8_t* src, bool controls) {
        Sensitivity upper;
        if (controls) {
            upper.add(row);
            upper.normalize();
        }
        for (int r = 0; r < F; ++r) {
            double dot = 0, err[4]{};
            for (int i = 0; i < N; i += 32, src += 17) {
                Hist plain{}, weighted{}, rotated{}, oracle{};
                double sum[16]{};
                for (int j = 0; j < 32; ++j) {
                    int q = (src[1 + j % 16] >> (4 * (j / 16))) & 15;
                    ++plain[q];
                    weighted[q] += a.gain[i + j];
                    if (controls) {
                        rotated[q] += a.gain[(i + j + N / 2) % N];
                        oracle[q] += upper.gain[i + j];
                    }
                    sum[q] += row.x[i + j];
                }
                double x = 0;
                for (int j = 0; j < 16; ++j) x += values[j] * sum[j];
                dot += std::ldexp(x, src[0] - 128);
                if (src[0] != 120 && src[0] != 121) continue;
                auto& t = d.tab[src[0] - 120];
                for (int p = 0; p < 4; ++p) {
                    Hist h{};
                    constexpr unsigned mix[] = {0, 1, 2, 4};
                    for (int j = 0; j < 16; ++j) h[j] = plain[j] * 32 * (4 - mix[p]) + weighted[j] * mix[p];
                    if (controls) {
                        for (int j = 0; j < 16; ++j) {
                            if (p == 0) h[j] = plain[j] * 32 + rotated[j];
                            if (p == 1) h[j] = plain[j] * 32 + weighted[j];
                            if (p == 2) h[j] = plain[j] * 32 + oracle[j];
                            if (p == 3) h[j] = oracle[j];
                        }
                    }
                    int b = t.choose(h).index;
                    double delta = 0;
                    for (int j = 0; j < 16; ++j) delta += sum[j] * (t.books[b][t.codes[j][b]] - units * values[j]);
                    err[p] += std::ldexp(delta, src[0] - 131);
                }
            }
            energy += dot * dot;
            for (int j = 0; j < 4; ++j) loss[j] += err[j] * err[j];
        }
    }
};
int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) return 1;
    Dictionary d(argv[2]);
    std::ifstream in(argv[3], std::ios::binary);
    auto data = std::make_unique<Row[]>(42 * layers);
    if (!in.read((char*)data.get(), sizeof(Row) * 42 * layers) || in.peek() != EOF) std::abort();
    auto prompts = [](int t) { return t < 2 ? 0 : t < 37 ? 1 : 2; };
    auto cal = std::make_unique<Sensitivity[]>(3 * layers);
    for (int i = 0; i < 42 * layers; ++i) {
        auto& row = data[i];
        if (row.layer != i % layers) std::abort();
        for (int id : row.ids)
            if (id < 0 || id >= experts) std::abort();
        for (int p = 0; p < 3; ++p)
            if (p != prompts(i / layers)) cal[p * layers + row.layer].add(row);
    }
    for (int i = 0; i < 3 * layers; ++i) cal[i].normalize();
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> inputs[4];
        for (int j = 0; j < 4; ++j) inputs[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
        constexpr int per = 42 * 12;
        Score scores[4 * per]{};
#pragma omp parallel num_threads(192)
        {
            if (omp_get_num_threads() != 192) std::abort();
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + (id / 96) * 24;
            int layer = q * 4 + node;
            for (int k = local; k < per; k += 48) {
                auto& r = data[layers * (k / 12) + layer];
                scores[node * per + k].eval(d, cal[prompts(k / 12) * layers + layer], r,
                                            inputs[node]->matrix(r.ids[(k / 2) % 6], k % 2), argc == 5);
            }
        }
        for (int i = 0; i < 4 * per; ++i) {
            auto& s = scores[i];
            std::printf("%d,%d,%d,%.15g,%.15g,%.15g,%.15g,%.15g\n", prompts(i % per / 12), q * 4 + i / per, i % 2,
                        s.energy, s.loss[0], s.loss[1], s.loss[2], s.loss[3]);
        }
        std::fflush(stdout);
    }
}
