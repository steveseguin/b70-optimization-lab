// Standalone parity test. Use the same image to record TP1 and check TP2/4.
// The input is the forced token stream written by muse_glimmer_rows.cpp.
#define ARCANE_MUSE_TEST_PROBE
#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace b70 {

struct MuseGlimmerProbe {
    static constexpr int E = 6656, V = 202048, L = 52;
    static inline std::vector<float> snapshots;
    static void observe(sycl::queue& q, const float* x, int, int m, int il) {
        if (snapshots.size() != size_t(L + 1) * m * E) throw std::logic_error("Bad row count");
        q.memcpy(snapshots.data() + size_t(il) * m * E, x, size_t(m) * E * sizeof(float));
    }

    static std::vector<float> read_logits(MuseGlimmerGraph& g, int scores) {
        std::vector<float> logits(size_t(scores) * V);
        if (!g.observed_split_) {
            g.devs_[0].q.memcpy(logits.data(), g.logits_, logits.size() * sizeof(float)).wait_and_throw();
            return logits;
        }
        // Split passes leave logits_ untouched. Each rank's rows have a
        // shorter stride, so gather vocabulary columns within each row.
        const int width = V / g.tp_;
        const TpColumnPlan plan(g.tp_, {width, width, width, width});
        std::vector<float> part(size_t(scores) * width);
        for (int r = 0; r < g.tp_; ++r) {
            const auto& head = g.head_slices_[r];
            if (head.start != plan.offset[r] || head.w.N != width || plan.total != V)
                throw std::logic_error("Unexpected split vocabulary layout");
            g.devs_[r].q.memcpy(part.data(), head.logits, part.size() * sizeof(float)).wait_and_throw();
            plan.copy_host(logits.data(), part.data(), r, scores);
        }
        return logits;
    }

    static void transport(MuseGlimmerGraph& g, bool peer) {
        if (!g.gather_) return;
        if (peer != g.gather_->p2p()) throw std::runtime_error("Unexpected collective transport");
        auto& comm = *g.gather_;
        for (const auto& plan : {*g.q_columns_, *g.ff_columns_, *g.out_columns_}) {
            for (int m : {1, 4, 7, 8, 31, 32, 256}) {
                std::vector<uint32_t> full(size_t(m) * plan.total);
                std::mt19937 rng(7103u + uint32_t(plan.total + m));
                for (auto& x : full) x = rng();
                full[0] = 0x80000000u;
                full.back() = 0x7fc00001u;
                comm.run(g.devs_, [&](int r) {
                    auto& q = g.devs_[r].q;
                    const size_t w = plan.width[r];
                    std::vector<uint32_t> local(size_t(m) * w), actual(full.size());
                    for (int row = 0; row < m; ++row)
                        std::copy_n(full.begin() + row * plan.total + plan.offset[r], w, local.begin() + row * w);
                    // Exercise both phases, including payloads with NaNs and signed zero.
                    for (int phase = 0; phase < 2; ++phase) {
                        if (phase) for (auto& x : local) x = ~x;
                        q.memcpy(comm.partial(r), local.data(), local.size() * 4).wait_and_throw();
                        comm.gather(r, q, plan, g.ranks_[r].full, m);
                        q.memcpy(actual.data(), g.ranks_[r].full, actual.size() * 4).wait_and_throw();
                        if (phase) for (auto& x : actual) x = ~x;
                        if (actual != full) throw std::runtime_error("Gathered bit pattern mismatch on rank " + std::to_string(r));
                    }
                });
            }
        }
        std::cout << "COLUMN_GATHER_PASS shapes=3 widths=7 phases=2 ranks=" << g.tp_ << " p2p=" << peer << std::endl;
    }

    static void stress(MuseGlimmerGraph& g) {
        if (!g.gather_) return;
        auto& comm = *g.gather_;
        const auto plan = *g.out_columns_;
        constexpr int packets = 320;
        std::vector<uint32_t*> trace(g.tp_);
        for (int r = 0; r < g.tp_; ++r)
            trace[r] = g.devs_[r].alloc_dev<uint32_t>(packets * E);
        comm.run(g.devs_, [&](int r) {
            VerifyScope verify(true);
            auto& q = g.devs_[r].q;
            for (uint32_t n = 0; n < packets; ++n) {
                auto* buf = reinterpret_cast<uint32_t*>(comm.partial(r));
                const uint32_t base = plan.offset[r];
                q.parallel_for(sycl::range<1>(plan.width[r]), [=](sycl::id<1> i) {
                    buf[i[0]] = (base + uint32_t(i[0])) ^ (n * 2654435761u);
                });
                comm.gather(r, q, plan, g.ranks_[r].full, 1);
                q.memcpy(trace[r] + n * E, g.ranks_[r].full, E * sizeof(uint32_t));
            }
        });
        std::vector<uint32_t> got(packets * E);
        for (int r = 0; r < g.tp_; ++r) {
            g.devs_[r].q.memcpy(got.data(), trace[r], got.size() * 4).wait_and_throw();
            for (uint32_t n = 0; n < packets; ++n) for (uint32_t i = 0; i < E; ++i)
                if (got[n * E + i] != (i ^ (n * 2654435761u))) throw std::runtime_error("Stale IPC phase");
        }
        // Inject a host exception after all device work has finished. No mailbox is left waiting on a peer.
        bool failed = false, blocked = false;
        try {
            comm.run(g.devs_, [](int r) { if (r == 1) throw std::runtime_error("injected"); });
        } catch (const std::runtime_error& e) { failed = std::string(e.what()) == "injected"; }
        try { comm.run(g.devs_, [](int) {}); } catch (const std::logic_error&) { blocked = true; }
        if (!failed || !blocked) throw std::runtime_error("Missing recovery guard");
        g.reset();
        transport(g, comm.p2p());
        std::cout << "REUSE_PASS packets=" << packets << " ranks=" << g.tp_ << std::endl;
    }

    static void run(MuseGlimmerGraph& g, const std::vector<int32_t>& ids, int prompt, const std::string& file, bool compare) {
        const bool record = g.tp_ == 1 && !compare;
        if (!env_flag("B70_XMX_PREFILL", false) || !g.uniform_q4k_ || g.uniform_prefill_ != compare || record == compare)
            throw std::runtime_error("Need XMX prefill, a generic TP1 reference and uniform candidates");
        if (record && std::ifstream(file, std::ios::binary)) throw std::runtime_error("Refusing to overwrite reference");
        std::fstream gold;
        gold.exceptions(std::ios::badbit | std::ios::failbit);
        gold.open(file, std::ios::binary | (record ? std::ios::out : std::ios::in));
        size_t nl = 0, nr = 0;
        int passes = 0, split_rows = 0, pick_count = 0;
        auto check = [&](const char* tag, std::vector<float>& data, int pos, int width, int scores) {
            const size_t bytes = data.size() * sizeof(float);
            if (record) {
                for (float x : data) if (!std::isfinite(x)) throw std::runtime_error("Nonfinite reference");
                gold.write(reinterpret_cast<const char*>(data.data()), bytes);
                return;
            }
            std::vector<float> expected(data.size());
            gold.read(reinterpret_cast<char*>(expected.data()), bytes);
            if (std::memcmp(expected.data(), data.data(), bytes) == 0) return;
            for (size_t i = 0; i < data.size(); ++i) {
                if (std::bit_cast<uint32_t>(expected[i]) == std::bit_cast<uint32_t>(data[i])) continue;
                std::fprintf(stderr, "%s pos=%d M=%d scores=%d index=%zu stage=%zu want=%a got=%a\n",
                             tag, pos, width, scores, i, i / (width * E), expected[i], data[i]);
                throw std::runtime_error("TP parity");
            }
        };
        auto pass = [&](const int32_t* data, int m, int scores, int commit = 0) {
            const int pos = g.current_pos();
            int32_t picks[8];
            snapshots.assign(size_t(L + 1) * m * E, NAN);
            g.observe_ = observe;
            g.forward(data, m, scores, picks);
            g.observe_ = nullptr;
            auto logits = read_logits(g, scores);
            check("residual", snapshots, pos, m, scores);
            check("logits", logits, pos, m, scores);
            // Equal raw scores alone do not exercise the split softcap/argmax fold.
            if (record) {
                gold.write(reinterpret_cast<const char*>(picks), scores * sizeof(*picks));
            } else {
                int32_t expected[8];
                gold.read(reinterpret_cast<char*>(expected), scores * sizeof(*expected));
                for (int i = 0; i < scores; ++i)
                    if (picks[i] != expected[i])
                        throw std::runtime_error("TP pick mismatch at position " + std::to_string(pos + m - scores + i));
            }
            if (g.observed_split_) split_rows += scores;
            pick_count += scores;
            nr += snapshots.size();
            nl += logits.size();
            ++passes;
            g.commit(data, commit ? commit : m);
            return picks[0];
        };
        g.reset();
        if (pass(ids.data(), prompt, 1) != ids.at(prompt)) throw std::runtime_error("Wrong first token");
        for (int m = 1; m <= 8; ++m) {
            const int pos = g.current_pos();
            if (pass(ids.data() + pos, m, m) != ids.at(pos + 1)) throw std::runtime_error("Wrong forced token");
        }
        for (int m : {8, 31, 32, 33, 127, 128, 256}) {
            g.reset();
            pass(ids.data(), m, 1);
        }
        g.reset();
        std::vector<int32_t> seq(8216);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = ids[i % ids.size()];
        for (int pos : {127, 2047, 4095, 6143, 8191}) {
            while (g.current_pos() < pos) {
                const int at = g.current_pos();
                g.forward_chunk(seq.data() + at, std::min(256, pos - at), false);
            }
            if (pos == 6143) {
                int32_t correction = -1;
                g.forward(seq.data() + pos, 1, 1, &correction);
                int32_t rejected[8];
                std::copy_n(seq.data() + pos, 8, rejected);
                rejected[1] = (correction + 1) % V;
                if (pass(rejected, 8, 8, 1) != correction || g.current_pos() != pos + 1)
                    throw std::runtime_error("Bad rollback at ring shift");
                seq[pos + 1] = correction;
                pass(seq.data() + pos + 1, 7, 7);
            } else {
                pass(seq.data() + pos, 8, 8);
            }
            std::cout << "CHECK position=" << pos << " passes=" << passes << std::endl;
        }
        if (!record && gold.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Unused gold records");
        gold.close();
        std::cout << "MUSE_TP_PASS ranks=" << g.tp_ << " passes=" << passes << " residuals=" << nr
                  << " logits=" << nl << " picks=" << pick_count << " split_rows=" << split_rows
                  << " fused=" << g.fused_small() << " reference=" << record << std::endl;
    }
};

} // namespace b70

int main(int argc, char** argv) try {
    const bool compare = argc == 5 && std::string(argv[4]) == "--compare";
    if (!compare && argc != 4) throw std::invalid_argument("GGUF TP REFERENCE.bin [--compare] < FORCED.input");
    const int tp = std::stoi(argv[2]);
    if (tp != 1 && tp != 2 && tp != 4) throw std::invalid_argument("Expected 1, 2 or 4 cards");
    int n, m;
    if (!(std::cin >> n >> m) || n < 1 || n > 256 || m < 37 || m > 4096 || n + m < 256)
        throw std::invalid_argument("Missing prompt and forced sequence");
    std::vector<int32_t> ids(n + m);
    for (auto& i : ids) if (!(std::cin >> i) || i < 0 || i >= 202048) throw std::invalid_argument("Invalid row");
    std::vector<int> cards(tp);
    std::iota(cards.begin(), cards.end(), 0);
    b70::GGUFFile target(argv[1]);
    b70::MuseGlimmerGraph graph(target, cards, 12288, false, 1);
    b70::MuseGlimmerProbe::transport(graph, b70::tp_p2p_env_enabled());
    b70::MuseGlimmerProbe::run(graph, ids, n, argv[3], compare);
    b70::MuseGlimmerProbe::stress(graph);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 1;
}
