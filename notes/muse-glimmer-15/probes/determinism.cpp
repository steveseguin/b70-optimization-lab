// Diagnostic only: is a Glimmer target pass bitwise repeatable on several cards?
// Prefills a synthetic prompt, records the logits of widths 1..8
// at the same position, then repeats each pass (with a drafter
// proposal in between, as in assisted decoding) and compares every logit bit.
// Usage: determ TARGET DRAFT CARDS ITER [PROMPT_ROWS=600] [PROPOSE=1]
#define ARCANE_MUSE_TEST_PROBE
#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace b70 {
struct MuseGlimmerProbe {
    static int run(MuseGlimmerGraph& g, int n_prompt, int iters, bool propose) {
        const int V = g.cfg_.vocab_size;
        std::vector<int32_t> ids(static_cast<size_t>(n_prompt), 0);
        for (int i = 0; i < n_prompt; ++i) ids[size_t(i)] = 1000 + int((int64_t(i) * 7919) % 150000);
        g.reset();
        int32_t cur = 0;
        for (int off = 0; off < n_prompt; off += muse::kPrefill) {
            const int n = std::min(muse::kPrefill, n_prompt - off);
            cur = g.forward_chunk(ids.data() + off, n, off + n == n_prompt);
        }
        std::printf("PROMPT rows=%d pos=%d first=%d tp=%zu\n", n_prompt, g.pos_, cur, g.devs_.size());
        int32_t in[8] = {cur, 1203, 4417, 30, 701, 8152, 3290, 224}, out[8], drafts[8];
        std::vector<float> ref[9], got(size_t(8) * V);
        int32_t ref_out[9][8];
        auto pass = [&](int M, std::vector<float>& dst, int32_t* picks) {
            g.forward(in, M, M, picks);
            dst.resize(size_t(M) * V);
            g.copy_last_logits(dst.data(), M);
        };
        bool split[9]{};
        for (int M = 1; M <= 8; ++M) {
            pass(M, ref[M], ref_out[M]);
            split[M] = g.last_forward_used_split_head();
            std::printf("HEAD M=%d path=%s logits=%zu\n", M, split[M] ? "split" : "full", ref[M].size());
        }
        long bad = 0, checked = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (int M = 1; M <= 8; ++M) {
                if (propose && g.assistant_) g.assistant_->propose(g.pos_, cur, 3, drafts);
                pass(M, got, out);
                if (g.last_forward_used_split_head() != split[M])
                    throw std::runtime_error("Head path changed for M=" + std::to_string(M));
                checked += long(M) * V;
                if (std::memcmp(got.data(), ref[M].data(), size_t(M) * V * sizeof(float)) ||
                    std::memcmp(out, ref_out[M], size_t(M) * sizeof(int32_t))) {
                    ++bad;
                    size_t first = 0, count = 0;
                    for (size_t i = 0; i < size_t(M) * V; ++i)
                        if (std::memcmp(&got[i], &ref[M][i], 4)) {
                            if (!count) first = i;
                            ++count;
                        }
                    std::printf("DIFF iter=%d M=%d values=%zu first=%zu row=%zu got=%a ref=%a picks", it, M, count,
                                first, first / size_t(V), got[first], ref[M][first]);
                    for (int m = 0; m < M; ++m) std::printf(" %d/%d", out[m], ref_out[M][m]);
                    std::puts("");
                    std::fflush(stdout);
                }
            }
            if ((it + 1) % 250 == 0) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("ITER %d bad=%ld checked=%ld %.1fs\n", it + 1, bad, checked, s);
                std::fflush(stdout);
            }
        }
        std::printf("DETERM_DONE bad=%ld of %ld passes\n", bad, 8L * iters);
        return bad ? 2 : 0;
    }
};
} // namespace b70

int main(int argc, char** argv) try {
    if (argc < 5 || argc > 7) throw std::invalid_argument("Expected TARGET DRAFT CARDS ITER [PROMPT_ROWS] [PROPOSE]");
    std::vector<int> cards;
    std::stringstream ss(argv[3]);
    for (std::string c; std::getline(ss, c, ',');) cards.push_back(std::stoi(c));
    const int iters = std::stoi(argv[4]);
    const int rows = argc > 5 ? std::stoi(argv[5]) : 600;
    if (iters < 1 || rows < 1 || rows > 12288 - 8) throw std::invalid_argument("Invalid iterations or prompt length");
    const bool propose = argc > 6 ? std::stoi(argv[6]) != 0 : true;
    b70::GGUFFile model(argv[1]), draft(argv[2], b70::GGUFFile::SingleFileOnly{});
    b70::MuseGlimmerGraph graph(model, cards, 12288, false, 1, &draft, 3);
    return b70::MuseGlimmerProbe::run(graph, rows, iters, propose);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
