// Standalone hardware check. Compile as the only translation unit, with the production SYCL flags.
// Input as in muse_glimmer_reference_input.py. A prompt alone requests fresh greedy output.
// Write the forced sequence to a local file for the independent dequantized CPU implementation.
#define ARCANE_MUSE_TEST_PROBE
#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

namespace b70 {
struct MuseGlimmerProbe {
    static constexpr int E = 6656, V = 202048, L = 52;
    static constexpr int probes[] = {0, 69, 122, 123, 129, 162, 166, 218, 255};
    static inline int first, count;
    static inline std::vector<float> snapshots;
    using Ids = std::vector<int32_t>;

    static void operators(MuseGlimmerGraph& g) {
        if (!g.uniform_q4k_) throw std::runtime_error("Expected the verified uniform Q4_K checkpoint");
        // The last of 257 valid blocks is in a partially filled workgroup.
        // Verify that even one flipped high bit in that block disables the path.
        std::vector<uint32_t> h(36 * 257);
        for (size_t i = 0; i < h.size(); i += 36) h[i + 1] = h[i + 3] = 0x01010101u;
        auto& q = g.devs_[0].q;
        DevWeight tiny;
        tiny.nbytes = h.size() * sizeof(uint32_t);
        tiny.ptr = g.devs_[0].alloc_dev<uint8_t>(tiny.nbytes);
        tiny.type = GGML_Q4_K;
        auto* bad = g.devs_[0].alloc_dev<uint32_t>(1);
        q.memset(bad, 0, sizeof(*bad));
        for (uint32_t expected : {0u, 1u, 1u}) {
            q.memcpy(tiny.ptr, h.data(), tiny.nbytes).wait_and_throw();
            q4k_uniform::check(q, tiny, bad);
            uint32_t observed = 2;
            q.memcpy(&observed, bad, sizeof(observed)).wait_and_throw();
            if (observed != expected) throw std::runtime_error("Device block validation failed");
            h[h.size() - 35] ^= 1u << 31;
        }
        // All distinct matrix dimensions from the target. Use the normal
        // single-row launcher from this very image as the arithmetic oracle.
        const auto& l = g.ranks_[0].layers.front();
        std::mt19937 rng(551);
        std::vector<float> input(8 * 19968), result(8 * V), gold(8 * V);
        for (float& v : input) v = float(int32_t(rng())) / 1000000000.f;
        q.memcpy(g.ranks_[0].up, input.data(), input.size() * sizeof(float)).wait_and_throw();
        VerifyScope scope(true);
        size_t compared = 0;
        for (const DevWeight* w : {&l.wq, &l.wk, &l.wo, &l.ff_gate, &l.down,
                                   static_cast<const DevWeight*>(&g.head_)}) {
            for (int i = 0; i < 8; ++i)
                launch_gemm(q, w->type, w->ptr, g.ranks_[0].up + i * w->K, g.logits_ + i * w->N, w->N, w->K, 1);
            q.memcpy(gold.data(), g.logits_, 8 * w->N * sizeof(float)).wait_and_throw();
            for (int m = 1; m <= 8; ++m) {
                g.project(q, *w, g.ranks_[0].up, g.logits_, m);
                const int n = w->N * m;
                q.memcpy(result.data(), g.logits_, n * sizeof(float)).wait_and_throw();
                if (std::memcmp(result.data(), gold.data(), n * sizeof(float)) != 0)
                    throw std::runtime_error("Unequal projection for M=" + std::to_string(m) +
                                             " N=" + std::to_string(w->N) + " K=" + std::to_string(w->K));
                compared += n;
            }
        }
        std::printf("Q4K shapes=6 widths=8 exact_outputs=%zu\n", compared);
        std::fflush(stdout);
    }

    static void observe(sycl::queue& q, const float* x, int pos, int rows, int layer) {
        for (int j = 0; j < count; ++j) {
            const int row = first + probes[j] - pos;
            if (row >= 0 && row < rows)
                q.memcpy(snapshots.data() + (layer * count + j) * E, x + row * E, E * sizeof(float))
                    .wait_and_throw();
        }
    }

    static void copy(MuseGlimmerGraph& g, float* out, int rows) {
        g.devs_[0].q.memcpy(out, g.logits_, size_t(rows) * V * sizeof(float)).wait_and_throw();
        for (int j = 0; j < rows * V; ++j)
            if (!std::isfinite(out[j])) throw std::runtime_error("Non-finite logit");
    }

    static void compare(const float* expected, const float* actual, int rows, int pos, int width) {
        if (std::memcmp(expected, actual, size_t(rows) * V * sizeof(float)) == 0) return;
        for (int j = 0; j < rows * V; ++j) {
            if (std::memcmp(expected + j, actual + j, sizeof(float))) {
                std::fprintf(stderr, "M=%d pos=%d index=%d serial=%a batched=%a\n",
                             width, pos + j / V, j % V, expected[j], actual[j]);
                throw std::runtime_error("Unequal raw logits");
            }
        }
    }

    static void stream(MuseGlimmerGraph& g, Ids& ids, int n, int m, bool forced, const std::string& prefix) {
        first = n - 1;
        count = int(std::count_if(std::begin(probes), std::end(probes), [&](int i) { return i < m; }));
        snapshots.assign((L + 1) * count * E, NAN);
        std::vector<float> gold(size_t(m) * V), tmp(8 * V);
        g.reset();
        g.observe_ = observe;
        for (int i = 0; i < m; ++i) {
            const int32_t next = i == 0 ? g.forward_chunk(ids.data(), n, true)
                                        : g.forward_chunk(ids.data() + n + i - 1, 1, true);
            if (forced && next != ids[n + i]) throw std::runtime_error("Serial ID mismatch at " + std::to_string(i));
            ids[n + i] = next;
            copy(g, gold.data() + size_t(i) * V, 1);
        }
        g.observe_ = nullptr;
        for (float x : snapshots) if (!std::isfinite(x)) throw std::runtime_error("Missing residual");
        std::ofstream dump;
        dump.exceptions(std::ios::badbit | std::ios::failbit);
        dump.open(prefix + ".bin", std::ios::binary);
        dump.write(reinterpret_cast<const char*>(snapshots.data()), snapshots.size() * sizeof(float));
        dump.close();
        dump.open(prefix + ".input");
        dump << n << ' ' << m;
        for (int32_t t : ids) dump << ' ' << t;
        dump << '\n';
        dump.close();
        std::printf("SERIAL n=%d m=%d forced=%d layers=%d probes=%d\n", n, m, forced, L + 1, count);
        std::fflush(stdout);
        for (int width = 1; width <= 8; ++width) {
            g.uniform_q4k_ = width != 1;
            g.reset();
            if (g.forward_chunk(ids.data(), n, true) != ids[n]) throw std::runtime_error("Reset changed prefill");
            copy(g, tmp.data(), 1);
            compare(gold.data(), tmp.data(), 1, n - 1, width);
            for (int i = 1; i < m; i += width) {
                const int rows = std::min(width, m - i);
                const int32_t* block = ids.data() + n + i - 1;
                int32_t next[8];
                g.forward(block, rows, rows, next);
                copy(g, tmp.data(), rows);
                compare(gold.data() + size_t(i) * V, tmp.data(), rows, n + i - 1, width);
                if (!std::equal(next, next + rows, block + 1)) throw std::runtime_error("Wrong target ID");
                g.commit(block, rows);
            }
            if (g.current_pos() != n + m - 1) throw std::runtime_error("Wrong final position");
            std::printf("ROWS M=%d exact_logits=%zu\n", width, size_t(m) * V);
            std::fflush(stdout);
        }
    }

    // Score a block without committing it, then overwrite it with the same
    // inputs one at a time. No prompt cache, no host-side KV rewinds.
    static void boundaries(MuseGlimmerGraph& g, const Ids& ids) {
        g.reset();
        Ids input(8200);
        for (size_t i = 0; i < input.size(); ++i) input[i] = ids[i % ids.size()];
        std::array<std::vector<float>, 9> logits;
        for (int m = 1; m <= 8; ++m) logits[m].resize(m * V);
        for (int pos : {0, 61, 125, 189, 253, 509, 1021, 2045, 4093, 6140, 8189}) {
            while (g.current_pos() < pos) {
                const int cur = g.current_pos();
                g.forward_chunk(input.data() + cur, std::min(256, pos - cur), false);
            }
            const auto* source = input.data() + pos;
            for (int m = 8; m >= 2; --m) {
                int32_t next[8];
                g.forward(source, m, m, next);
                copy(g, logits[m].data(), m);
            }
            for (int row = 0; row < 8; ++row) {
                g.forward_chunk(source + row, 1, true);
                copy(g, logits[1].data(), 1);
                for (int m = std::max(2, row + 1); m <= 8; ++m)
                    compare(logits[1].data(), logits[m].data() + row * V, 1, pos + row, m);
            }
            std::printf("BOUNDARY pos=%d exact_logits=%zu\n", pos, size_t(35) * V);
            std::fflush(stdout);
        }
    }
};
} // namespace b70

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 5) throw std::invalid_argument("Expected: MODEL CARD PREFIX [--boundaries]");
    int n, m;
    if (!(std::cin >> n >> m) || n < 1 || n > 256 || m < 2 || m > 512)
        throw std::invalid_argument("Invalid prompt or generation count");
    b70::MuseGlimmerProbe::Ids ids(n + m);
    for (int i = 0; i < n; ++i) if (!(std::cin >> ids[i])) throw std::invalid_argument("Short prompt");
    std::cin >> std::ws;
    const bool forced = !std::cin.eof();
    if (forced) {
        for (int i = n; i < n + m; ++i)
            if (!(std::cin >> ids[i])) throw std::invalid_argument("Short reference");
    }
    for (auto id : ids) if (id < 0 || id >= b70::MuseGlimmerProbe::V) throw std::invalid_argument("Invalid ID");
    b70::GGUFFile gguf(argv[1]);
    b70::MuseGlimmerGraph g(gguf, {std::stoi(argv[2])}, 12288, false, 1);
    b70::MuseGlimmerProbe::operators(g);
    b70::MuseGlimmerProbe::stream(g, ids, n, m, forced, argv[3]);
    if (argc == 5) {
        if (std::string(argv[4]) != "--boundaries") throw std::invalid_argument("Expected --boundaries");
        b70::MuseGlimmerProbe::boundaries(g, ids);
    }
    std::puts("MUSE_ROWS_PASS");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
