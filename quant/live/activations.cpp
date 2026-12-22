// Tiny calibration diagnostic. For the live single-token route inputs,
// compare equal-count groups at higher precision on gate/up only. No
// calibration/evaluation overlap. Accumulate in double on the same inputs.
#include "../c4n.hpp"
#include <numeric>
#include <algorithm>
#include <memory>
#include <vector>
using namespace mx;

struct Step {
    int layer, ids[6];
    float x[N];
};
static_assert(sizeof(Step) == 20508);
constexpr int nb = N / 32;
using Mask = std::array<bool, nb>;
Mask calibrate(const std::vector<Step>& data, int end) {
    double energy[nb]{};
    for (int i = 0; i < end; ++i)
        for (int j = 0; j < N; ++j) energy[j / 32] += double(data[i].x[j]) * data[i].x[j];
    int order[nb];
    std::iota(order, order + nb, 0);
    std::stable_sort(order, order + nb, [&](int a, int b) { return energy[a] > energy[b]; });
    Mask keep{};
    for (int j = 0; j < nb / 2; ++j) keep[order[j]] = true;
    return keep;
}

struct Error {
    double energy = 0, near = 0, fit = 0, even = 0, odd = 0, aware = 0;
    void eval(const uint8_t* src, const Step& t, const Mask& keep) {
        // The two native-alphabet rounding rules both leave uncommon scales
        // and 121 untouched. Values are doubled E2M1 integers.
        constexpr int near_lut[8] = {0, 2, 2, 2, 4, 6, 8, 12};
        constexpr int fit_lut[8] = {0, 0, 3, 3, 3, 6, 8, 12};
        for (int r = 0; r < F; ++r) {
            double native = 0, a = 0, b = 0, c = 0, d = 0, f = 0;
            for (int k = 0; k < nb; ++k, src += 17) {
                double x = 0, da = 0, db = 0;
                for (int j = 0; j < 32; ++j) {
                    int q = (src[1 + j % 16] >> (j / 16 * 4)) & 15;
                    double v = t.x[k * 32 + j];
                    x += values[q] * v;
                    if (src[0] == 120) {
                        v *= q & 8 ? -1 : 1;
                        da += (near_lut[q & 7] - values[q & 7]) * v;
                        db += (fit_lut[q & 7] - values[q & 7]) * v;
                    }
                }
                native += std::ldexp(x, src[0] - 128);
                a += da;
                b += db;
                c += k % 2 ? da : db;
                d += k % 2 ? db : da;
                f += keep[k] ? da : db;
            }
            energy += native * native;
            near += a * a / 65536;
            fit += b * b / 65536;
            odd += c * c / 65536;
            even += d * d / 65536;
            aware += f * f / 65536;
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 4) throw std::runtime_error("activations DIRECTORY INPUT TRAIN_STEPS");
    std::ifstream in(argv[2], std::ios::binary);
    if (!in) return 1;
    std::vector<Step> samples[layers];
    Step t;
    int pos = 0;
    while (in.read((char*)&t, sizeof t)) {
        if (t.layer != pos % layers) std::abort();
        for (int e : t.ids)
            if (e < 0 || e >= experts) std::abort();
        double norm = 0;
        for (float x : t.x) norm += double(x) * x;
        if (!std::isfinite(norm) || norm == 0) std::abort();
        samples[t.layer].push_back(t);
        ++pos;
    }
    int train = std::stoi(argv[3]), steps = pos / layers;
    if (in.gcount() || pos % layers || steps <= train || train <= 0) std::abort();
    for (int q = 0; q < 10; ++q) {
        std::unique_ptr<Layer> inputs[4];
        Mask keep[4];
        for (int j = 0; j < 4; ++j) {
            inputs[j] = std::make_unique<Layer>(argv[1], q * 4 + j);
            keep[j] = calibrate(samples[4 * q + j], train);
        }
        int per_node = (steps - train) * 6 * 2;
        std::vector<Error> results(4 * per_node);
#pragma omp parallel num_threads(192)
        {
            if (omp_get_num_threads() != 192) std::abort();
            int id = omp_get_thread_num();
            c4n::pin(id);
            int node = (id % 96) / 24, local = id % 24 + (id / 96) * 24;
            for (int k = local; k < per_node; k += 48) {
                auto& row = samples[q * 4 + node][train + k / 12];
                auto p = inputs[node]->matrix(row.ids[k / 2 % 6], k % 2);
                results[node * per_node + k].eval(p, row, keep[node]);
            }
        }
        for (int i = 0; i < 4 * per_node; ++i) {
            auto& e = results[i];
            std::printf("%d,%d,%d,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g\n", q * 4 + i / per_node,
                        train + (i % per_node) / 12, i % 2, e.energy, e.near, e.fit, e.odd, e.even, e.aware);
        }
        std::fflush(stdout);
    }
}
