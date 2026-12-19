// Diagnostic only: cost of the Glimmer four-card column gathers at decode/verify sizes.
// One "step" = 52 layers x (producer, gather q, producer, gather out, producer, gather ff, producer, gather out).
// Arm "gather": real TpRowGather over P2P. Arm "local": the same producers with a local copy of the same size.
// Usage: gather_steps CARDS ROWS STEPS (B70_TP_GATHER_FUSED applies only with gather-one-launch.patch)
#include "tp_row_gather.hpp"
#include <chrono>
#include <cstdio>
#include <sstream>
using namespace b70;
int main(int argc, char** argv) {
    std::vector<int> cards;
    { std::stringstream ss(argv[1]); std::string t; while (std::getline(ss, t, ',')) cards.push_back(std::stoi(t)); }
    const int rows = std::atoi(argv[2]), steps = std::atoi(argv[3]);
    const int tp = int(cards.size());
    auto gpus = enumerate_intel_gpus();
    std::vector<DeviceContext> devs;
    for (int c : cards) devs.emplace_back(gpus.at(c), c);
    const TpColumnPlan q_cols(tp, tp == 4 ? std::array<int, 4>{1024, 1024, 1024, 1024} : std::array<int, 4>{2048, 2048, 0, 0});
    const TpColumnPlan out_cols(tp, tp == 4 ? std::array<int, 4>{1664, 1664, 1664, 1664} : std::array<int, 4>{3328, 3328, 0, 0});
    const TpColumnPlan ff_cols(tp, tp == 4 ? std::array<int, 4>{5120, 5120, 4864, 4864} : std::array<int, 4>{9984, 9984, 0, 0});
    TpRowGather g;
    g.init(devs, 8, ff_cols.peak, ff_cols.total);
    std::vector<float*> full(tp), scratch(tp);
    for (int r = 0; r < tp; ++r) {
        full[r] = devs[r].alloc_dev<float>(size_t(8) * ff_cols.total);
        scratch[r] = devs[r].alloc_dev<float>(size_t(8) * ff_cols.total);
        devs[r].q.fill(full[r], 0.0f, size_t(8) * ff_cols.total).wait();
    }
    const TpColumnPlan* plans[4] = {&q_cols, &out_cols, &ff_cols, &out_cols};
    for (int arm = 0; arm < 6; ++arm) {
        const bool real = arm % 2 == 0;
        std::vector<double> submit_ms(tp);
        for (int r = 0; r < tp; ++r) devs[r].q.fill(full[r], 0.0f, size_t(8) * ff_cols.total).wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < steps; ++s) {
            g.run(devs, [&](int r) {
                auto& q = devs[r].q;
                auto ts = std::chrono::steady_clock::now();
                for (int l = 0; l < 52; ++l)
                    for (int k = 0; k < 4; ++k) {
                        const TpColumnPlan& p = *plans[k];
                        float* part = g.partial(r);
                        const size_t n = size_t(rows) * p.width[r];
                        float* src = full[r];
                        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { part[i] = src[i] + 1.0f; });
                        if (real) {
                            g.gather(r, q, p, full[r], rows);
                        } else {
                            float* dst = full[r];
                            float* tmp = scratch[r];
                            const size_t nt = size_t(rows) * p.total;
                            q.parallel_for(sycl::range<1>(nt), [=](sycl::id<1> i) { tmp[i] = part[i % n]; });
                            q.parallel_for(sycl::range<1>(nt), [=](sycl::id<1> i) { dst[i] = tmp[i]; });
                        }
                    }
                submit_ms[r] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
            });
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / steps;
        uint64_t sum = 0;
        for (int r = 0; r < tp; ++r) {
            std::vector<uint32_t> h(size_t(8) * ff_cols.total);
            devs[r].q.memcpy(h.data(), full[r], h.size() * 4).wait();
            for (size_t i = 0; i < h.size(); ++i) sum += (uint64_t(h[i]) + 1) * (2 * i + 1 + uint64_t(r) * 1000003);
        }
        std::printf("ARM %s rows=%d tp=%d step_ms=%.3f per_gather_us=%.2f submit_ms_r0=%.3f checksum=%016llx\n",
                    real ? "gather" : "local", rows, tp, ms, ms * 1000.0 / 208.0, submit_ms[0] / steps,
                    (unsigned long long)sum);
        std::fflush(stdout);
    }
    return 0;
}
