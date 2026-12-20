// Diagnostic timing probe only (not a benchmark, never a headline).
// One, two or four cards (CARDS = comma list). Splits a Glimmer DFlash-2 step into target projections, the rest
// of the target pass and the assistant proposal, at the real layer shapes.
// Usage: steps TARGET DRAFT CARD [PROMPT_ROWS] [REPS]
#define ARCANE_MUSE_TEST_PROBE
#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace b70 {
struct MuseGlimmerProbe {
    using clk = std::chrono::steady_clock;

    template <class F>
    static double median_ms(int reps, F&& f) {
        std::vector<double> v;
        for (int i = 0; i < reps; ++i) {
            const auto t0 = clk::now();
            f();
            v.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }

    static void run(MuseGlimmerGraph& g, int n_prompt, int reps) {
        auto& dev = g.devs_[0];
        auto& q = dev.q;
        std::vector<int32_t> ids(static_cast<size_t>(n_prompt), 0);
        for (int i = 0; i < n_prompt; ++i) ids[size_t(i)] = 1000 + int((int64_t(i) * 7919) % 150000);
        g.reset();
        int32_t cur = g.forward_chunk(ids.data(), n_prompt, true);
        std::printf("PROMPT rows=%d pos=%d tp=%d\n", n_prompt, g.pos_, g.tp_);
        constexpr size_t kMaxK = 19968, kMaxN = 202048;
        float* src = dev.alloc_dev<float>(8 * kMaxK);
        float* dst = dev.alloc_dev<float>(8 * kMaxN);
        std::vector<float> host(8 * kMaxK);
        for (size_t i = 0; i < host.size(); ++i) host[i] = float(int(i % 97) - 48) * 0.0137f;
        q.memcpy(src, host.data(), host.size() * sizeof(float)).wait_and_throw();
        auto& layers = g.ranks_[0].layers;
        for (int M : {1, 4}) {
            VerifyScope verify(true);
            auto all = [&] {
                for (auto& w : layers)
                    for (const DevWeight* p : {&w.wq, &w.wk, &w.wv, &w.gate, &w.wo, &w.ff_gate, &w.up, &w.down})
                        g.project(q, *p, src, dst, M);
                q.wait_and_throw();
            };
            auto head = [&] {
                g.project(q, g.head_, src, dst, M);
                q.wait_and_throw();
            };
            all();
            std::printf("RANK0_PROJ M=%d layers_ms=%.3f head_ms=%.3f\n", M, median_ms(reps, all), median_ms(reps, head));
        }
        int32_t in[8], out[8];
        for (int M = 1; M <= 5; ++M) {
            for (int i = 0; i < M; ++i) in[i] = ids[size_t(i)];
            auto f = [&] { g.forward(in, M, M, out); };
            auto body_only = [&] { g.forward(in, M, 0, out); for (auto& d : g.devs_) d.q.wait_and_throw(); };
            f();
            std::printf("TARGET M=%d ms=%.3f no_head_ms=%.3f\n", M, median_ms(reps, f), median_ms(reps, body_only));
        }
        for (int k = 1; k <= 4; ++k) {
            auto f = [&] { g.assistant_->propose(g.pos_, cur, k, in + 1); };
            f();
            std::printf("PROPOSE k=%d ms=%.3f\n", k, median_ms(reps, f));
        }
        for (int k : {3}) {
            g.set_fixed_spec_depth(k);
            g.reset();
            cur = g.forward_chunk(ids.data(), n_prompt, true);
            std::vector<int32_t> o;
            int tried = 0, kept = 0, steps = 0, tokens = 0, guessed = 0, accepted = 0;
            const auto t0 = clk::now();
            while (tokens < 160) {
                g.decode_step_mtp(cur, 160 - tokens, o, &tried, &kept, nullptr);
                cur = o.back();
                tokens += int(o.size());
                guessed += tried;
                accepted += kept;
                ++steps;
            }
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            std::printf("STEP k=%d steps=%d tokens=%d guessed=%d kept=%d ms_per_step=%.3f tok_s=%.2f\n", k, steps,
                        tokens, guessed, accepted, ms / steps, 1000.0 * tokens / ms);
        }
    }
};
} // namespace b70

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 6) throw std::invalid_argument("Expected TARGET DRAFT CARD [PROMPT_ROWS] [REPS]");
    const int rows = argc > 4 ? std::stoi(argv[4]) : 200;
    const int reps = argc > 5 ? std::stoi(argv[5]) : 15;
    b70::GGUFFile model(argv[1]), draft(argv[2], b70::GGUFFile::SingleFileOnly{});
    std::vector<int> cards;
    for (size_t p = 0, e; p <= std::string(argv[3]).size(); p = e + 1) {
        e = std::string(argv[3]).find(',', p);
        if (e == std::string::npos) e = std::string(argv[3]).size();
        cards.push_back(std::stoi(std::string(argv[3]).substr(p, e - p)));
    }
    b70::MuseGlimmerGraph graph(model, cards, 12288, false, 1, &draft, 7);
    b70::MuseGlimmerProbe::run(graph, rows, reps);
    std::puts("MUSE_STEPS_DONE");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
