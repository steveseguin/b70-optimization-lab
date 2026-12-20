// Diagnostic timing probe only (not a benchmark, never a headline).
// Two or four cards (CARDS = comma list). Times the target pass and the DFlash-2 commit for a 256-row chunk and
// a 4-row step, a prompt / 200-token generation / reset cycle, and one 3-token proposal.
// Usage: prefill_tp TARGET DRAFT CARDS [PROMPT_ROWS] [REPS]; B70_MUSE_DRAFT_SPLIT=0/1 selects the draft layout.
#define ARCANE_MUSE_TEST_PROBE
#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"
#include <algorithm>
#include <cstdlib>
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
        std::vector<int32_t> ids(static_cast<size_t>(std::max(n_prompt, 300)), 0);
        for (int i = 0; i < int(ids.size()); ++i) ids[size_t(i)] = 1000 + int((int64_t(i) * 7919) % 150000);
        const char* split = std::getenv("B70_MUSE_DRAFT_SPLIT");
        std::printf("SPLIT=%s tp=%d assistant_split=%d\n", split ? split : "(default)", g.tp_,
                    g.assistant_ ? int(g.assistant_->split()) : -1);
        for (int n : {n_prompt, 4}) {
            std::vector<double> fw, cm;
            for (int i = 0; i < reps; ++i) {
                g.reset();
                if (n < n_prompt) g.forward_chunk(ids.data(), n_prompt, true);
                int32_t next = -1;
                const int32_t* in = ids.data() + (n < n_prompt ? 0 : 0);
                const auto t0 = clk::now();
                g.forward(in, n, 1, &next);
                const auto t1 = clk::now();
                g.commit(in, n);
                const auto t2 = clk::now();
                fw.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                cm.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }
            std::sort(fw.begin(), fw.end());
            std::sort(cm.begin(), cm.end());
            std::printf("ROWS=%d forward_ms=%.3f commit_ms=%.3f\n", n, fw[fw.size() / 2], cm[cm.size() / 2]);
        }
        // A/B pattern: prompt (256 + 44 rows), 200 generated tokens, reset, repeat.
        g.set_fixed_spec_depth(3);
        for (int cycle = 0; cycle < 4; ++cycle) {
            g.reset();
            const auto t0 = clk::now();
            g.forward_chunk(ids.data(), 256, false);
            int32_t c = g.forward_chunk(ids.data() + 256, 44, true);
            const auto t1 = clk::now();
            std::vector<int32_t> o;
            int tried = 0, kept = 0, tokens = 0, steps = 0;
            while (tokens < 200) {
                g.decode_step_mtp(c, 200 - tokens, o, &tried, &kept, nullptr);
                c = o.back();
                tokens += int(o.size());
                ++steps;
            }
            const auto t2 = clk::now();
            std::printf("CYCLE %d prompt_ms=%.3f decode_ms_per_step=%.3f steps=%d\n", cycle,
                        std::chrono::duration<double, std::milli>(t1 - t0).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count() / steps, steps);
        }
        g.reset();
        int32_t cur = g.forward_chunk(ids.data(), n_prompt, true);
        int32_t out[8];
        auto f = [&] { g.assistant_->propose(g.pos_, cur, 3, out); };
        f();
        std::printf("PROPOSE k=3 ms=%.3f\n", median_ms(reps, f));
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
