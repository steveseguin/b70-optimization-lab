// Standalone hardware gate. Build with the engine SYCL flags. Input is the
// prompt and forced serial IDs emitted by muse_glimmer_rows.cpp.
#define ARCANE_MUSE_TEST_PROBE
#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"
#include <bit>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + \
    " failed: " #expr); } while (false)

namespace b70::muse::df2 {
struct Probe {
    static void inspect(Assistant& a, int pos, int32_t anchor, const char* path) {
        CHECK(a.committed_ == pos && pos <= 256 && a.uniform_);
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        auto copy = [&](const void* ptr, size_t bytes) {
            std::vector<char> tmp(bytes);
            a.queue_.memcpy(tmp.data(), ptr, bytes).wait_and_throw();
            out.write(tmp.data(), bytes);
        };
        const int32_t dims[] = {pos, anchor, proposals};
        out.write(reinterpret_cast<const char*>(dims), sizeof(dims));
        copy(a.tapped_, size_t(pos) * features * sizeof(float));
        int32_t chosen[proposals];
        a.propose(pos, anchor, proposals, chosen);
        copy(a.s_.norm, proposals * embd * sizeof(float));
        copy(a.s_.gate, proposals * rank * sizeof(float));
        copy(a.cand_, proposals * topk * sizeof(sampler::Cand));
        out.write(reinterpret_cast<const char*>(chosen), sizeof(chosen));
        CHECK(a.committed_ == pos);
    }

    static void operators(DeviceContext& d) {
        auto& q = d.q;
        // A negative gate reverses slot 0 and 1. The next token depends on
        // the chosen slot, not on the highest original unary logit.
        auto* pred = d.alloc_dev<uint16_t>(vocab * rank);
        auto* succ = d.alloc_dev<uint16_t>(vocab * rank);
        auto* logits = d.alloc_dev<float>(vocab * proposals);
        auto* gate = d.alloc_dev<float>(rank * proposals);
        auto* cand = d.alloc_dev<sampler::Cand>(topk * proposals);
        auto* counts = d.alloc_dev<uint32_t>(proposals);
        auto* picks = d.alloc_dev<int32_t>(proposals);
        q.memset(pred, 0, vocab * rank * sizeof(uint16_t));
        q.memset(succ, 0, vocab * rank * sizeof(uint16_t));
        auto last = [&](uint16_t* table, int id, float value) {
            const uint16_t word = uint16_t(std::bit_cast<uint32_t>(value) >> 16);
            q.memcpy(table + id * rank + rank - 1, &word, sizeof(word)).wait_and_throw();
        };
        const int A = 90000, B = 12000, C = 25000, D = 430, anchor = vocab - 1;
        last(pred, anchor, 1); last(pred, A, 8); last(pred, B, 2); last(pred, C, 1);
        last(succ, B, -1); last(succ, D, 1);
        last(succ, 14, -1000); // rank 17 at the first step, must never enter top-k
        std::vector<float> l(vocab * proposals, -1000), g(rank * proposals, 0);
        for (int i = 0; i <= 14; ++i) l[i] = float(-i);
        l[A] = 4; l[B] = 3;
        l[vocab + C] = 4; l[vocab + D] = 3;
        g[rank - 1] = -2;
        g[2 * rank - 1] = 0.25f;
        // Tie after transition scoring retains the earlier candidate, even when the other ID is smaller.
        l[2 * vocab + C] = 4; l[2 * vocab + D] = 3;
        g[3 * rank - 1] = 1;
        for (int s = 3; s < proposals; ++s) {
            l[s * vocab + A] = l[s * vocab + B] = 1;
            l[s * vocab + 1] = std::numeric_limits<float>::infinity();
        }
        std::vector<int32_t> ids(proposals);
        auto run = [&](int n) {
            q.memcpy(gate, g.data(), g.size() * sizeof(float)).wait_and_throw();
            q.memcpy(logits, l.data(), l.size() * sizeof(float)).wait_and_throw();
            select(q, logits, cand, counts, pred, succ, gate, picks, anchor, n);
            q.memcpy(ids.data(), picks, n * sizeof(int32_t)).wait_and_throw();
        };
        for (int n = 1; n <= proposals; ++n) {
            run(n);
            for (int i = 0; i < n; ++i) CHECK(ids[i] == (i == 1 || i == 2 ? C : B));
        }
        g[rank - 1] = std::numeric_limits<float>::quiet_NaN();
        run(3);
        CHECK(ids[0] == -1 && ids[1] == -1 && ids[2] == -1);
        g[rank - 1] = 0;
        std::fill_n(l.data(), vocab, -std::numeric_limits<float>::infinity());
        for (int i = 0; i < topk - 1; ++i) l[i] = float(i);
        run(1);
        CHECK(ids[0] == -1);

        // Distinct exact dyadic inputs expose incorrect tap, side, row or group offsets.
        std::vector<float> base(embd * 4), dyn(max_rows * dynamic), src(max_rows * embd), got(src.size());
        for (int i = 0; i < int(src.size()); ++i) src[i] = float(i % 23 - 11) / 16;
        for (int i = 0; i < int(base.size()); ++i) base[i] = float(i % 19 - 9) / 8;
        for (int i = 0; i < int(dyn.size()); ++i) dyn[i] = float(i % 11 - 5) / 4;
        float* bs = d.alloc_dev<float>(base.size());
        float* dy = d.alloc_dev<float>(dyn.size());
        float* x = d.alloc_dev<float>(src.size());
        float* y = d.alloc_dev<float>(src.size());
        q.memcpy(bs, base.data(), base.size() * 4).wait_and_throw();
        q.memcpy(dy, dyn.data(), dyn.size() * 4).wait_and_throw();
        q.memcpy(x, src.data(), src.size() * 4).wait_and_throw();
        for (int side : {0, 1}) {
            q.fill(y, 3.f, src.size());
            const sycl::nd_range<1> launch(src.size(), 256);
            if (side) q.parallel_for(launch, Conv<true>{x, bs, dy, y});
            else q.parallel_for(launch, Conv<false>{x, bs, dy, y});
            q.memcpy(got.data(), y, got.size() * 4).wait_and_throw();
            for (int t = 0; t < max_rows; ++t) for (int c = 0; c < embd; ++c) {
                float ref = side ? 3.f : 0.f;
                for (int j = 0; j <= std::min(1, t); ++j) {
                    const auto w = base[(2 * side + j) * embd + c] + dyn[(4 * t + 2 * side + j) * 416 + c / 16];
                    ref += w * src[(t - j) * embd + c];
                }
                CHECK(got[t * embd + c] == ref);
            }
        }
        std::cout << "DF2_OPERATORS_PASS conv=" << 2 * src.size() << " selector_widths=7" << std::endl;
    }
};
} // namespace b70::muse::df2

namespace b70 {
struct MuseGlimmerProbe {
    static void run(MuseGlimmerGraph& g, const std::vector<int32_t>& ids, int n, const char* file, bool deep) {
        using Clock = std::chrono::steady_clock;
        CHECK(g.assistant_ && !g.supports_prompt_lookup() && !g.set_runtime_option("prompt_lookup", 2));
        if (deep) muse::df2::Probe::operators(g.devs_[0]);
        g.depth_lo_ = 3;
        CHECK(g.mtp_is_adaptive() && g.mtp_draft_count() == 7);
        for (int depth : {7, 3, 1, 5, 2, 4, 6}) {
            g.set_fixed_spec_depth(depth);
            g.reset();
            CHECK(!g.mtp_is_adaptive() && g.mtp_draft_count() == depth);
            int32_t cur = g.forward_chunk(ids.data(), n, true);
            CHECK(ids.at(n) == cur && g.current_pos() == n);
            if (depth == 7) muse::df2::Probe::inspect(*g.assistant_, n, cur, file);
            int guessed = 0, accepted = 0, steps = 0;
            std::vector<int32_t> out;
            int kept_at[8] = {};
            const auto start = Clock::now();
            while (g.current_pos() + 1 < int(ids.size())) {
                const int pos = g.current_pos(), left = int(ids.size()) - pos - 1;
                int tried = 0, kept = 0;
                g.decode_step_mtp(cur, left, out, &tried, &kept, nullptr);
                CHECK(tried == std::min(depth, left - 1) && kept >= 0 && kept <= tried);
                CHECK(int(out.size()) == kept + 1 && g.current_pos() == pos + kept + 1);
                for (int i = 0; i <= kept; ++i) CHECK(ids.at(pos + 1 + i) == out[i]);
                cur = out.back();
                ++steps; guessed += tried; accepted += kept;
                for (int i = 1; i <= kept; ++i) ++kept_at[i];
            }
            double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            CHECK(steps + accepted == int(ids.size()) - n - 1 && guessed > accepted && accepted > 0);
            std::cout << "DF2_DEPTH k=" << depth << " steps=" << steps << " kept=" << accepted
                      << " guessed=" << guessed << " seconds=" << seconds << " prefix=";
            for (int j = 1; j <= depth; ++j) std::cout << (j == 1 ? "" : ",") << kept_at[j];
            std::cout << std::endl;
        }
    }
};
} // namespace b70

int main(int argc, char** argv) try {
    if (argc < 5 || argc > 6) throw std::invalid_argument("Expected TARGET DRAFT CARD SNAPSHOT [--operators]");
    int n, m;
    CHECK(std::cin >> n >> m);
    CHECK(n > 0 && n <= 256 && m >= 64 && m <= 512);
    std::vector<int32_t> ids(n + m);
    for (auto& id : ids) CHECK((std::cin >> id) && id >= 0 && id < b70::muse::df2::vocab);
    b70::GGUFFile model(argv[1]), draft(argv[2], b70::GGUFFile::SingleFileOnly{});
    b70::MuseGlimmerGraph graph(model, {std::stoi(argv[3])}, 12288, false, 1, &draft, 7);
    b70::MuseGlimmerProbe::run(graph, ids, n, argv[4], argc == 6);
    std::cout << "MUSE_DF2_PASS" << std::endl;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
