// Diagnostic exactness + launch-cost probe for the fused Glimmer small kernels.
// Usage: fused CARD [ROUNDS]
// 1. Runs the current small-kernel sequence and the fused kernels on identical
//    random inputs over the Glimmer shapes (TP1/2/4, SWA ring twin rows, global
//    layers, M = 1..256, aliasing as in the graph) and requires every output and
//    cache byte to match.
// 2. Times the per-pass small-kernel chain (52 layers: 39 SWA, 13 global) both
//    ways at M = 1 and M = 4 in alternating rounds. Diagnostic only.
#include "device.hpp"
#include "xe2_ops.hpp"
#include "gemma4_ple_ops.hpp"
#include "gemma4_swa_kv_ring.hpp"
#include "muse_glimmer_fused.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace b70;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int D = 128, E = 6656, MaxM = 256, Cap = 4096, Rows = 2 * Cap;
constexpr float Eps = 1e-5f, PostEps = 1e-8f, Theta = 500000.0f;

struct Buf {
    sycl::queue& q;
    size_t n;
    void* p;
    Buf(sycl::queue& qq, size_t bytes) : q(qq), n(bytes), p(sycl::malloc_device(bytes, qq)) {
        if (!p) throw std::bad_alloc();
    }
    ~Buf() { sycl::free(p, q); }
    template <class T> T* as() const { return static_cast<T*>(p); }
};

std::mt19937 rng(1214);
std::vector<float> random_floats(size_t n, float scale) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& f : v) f = u(rng) * scale * (1.0f + float(rng() % 7));
    return v;
}

bool same(sycl::queue& q, const Buf& a, const Buf& b, size_t bytes, const char* what, size_t& checked) {
    std::vector<uint8_t> x(bytes), y(bytes);
    q.memcpy(x.data(), a.p, bytes);
    q.memcpy(y.data(), b.p, bytes).wait_and_throw();
    checked += bytes;
    if (!std::memcmp(x.data(), y.data(), bytes)) return true;
    for (size_t i = 0; i < bytes; ++i)
        if (x[i] != y[i]) {
            std::fprintf(stderr, "MISMATCH %s byte %zu\n", what, i);
            break;
        }
    return false;
}

void unfused_qk(sycl::queue& q, float* qb, float* kb, const float* vb, const float* qn, const float* kn,
                sycl::half* keys, sycl::half* values, int M, int hl, int kvl, bool swa, int pos, int row0) {
    launch_head_rmsnorm(q, qb, qn, M, hl, D, Eps);
    launch_head_rmsnorm(q, kb, kn, M, kvl, D, Eps);
    if (swa) {
        launch_rope(q, qb, M, hl, D, D, pos, Theta, false);
        launch_rope(q, kb, M, kvl, D, D, pos, Theta, false);
    }
    launch_kv_write_f16(q, kb, vb, keys, values, M, row0, kvl, D);
    if (swa) gemma4_ring::launch_mirror(q, false, keys, values, nullptr, nullptr, row0, M, Cap, kvl * D);
}

void fused_qk(sycl::queue& q, float* qb, float* kb, const float* vb, const float* qn, const float* kn,
              sycl::half* keys, sycl::half* values, int M, int hl, int kvl, bool swa, int pos, int row0) {
    muse::launch_qk_prep(q, qb, kb, vb, qn, kn, keys, values, M, hl, kvl, D, Eps, swa, pos, Theta, row0,
                         swa ? Cap : 0);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) throw std::invalid_argument("CARD [ROUNDS]");
    const int card = std::stoi(argv[1]);
    const int rounds = argc > 2 ? std::stoi(argv[2]) : 10;
    auto dev = enumerate_intel_gpus().at(card);
    sycl::queue q(sycl::context(dev), dev, sycl::property::queue::in_order{});

    const size_t qn = size_t(MaxM) * 32 * D, kn = size_t(MaxM) * 2 * D, cache = size_t(Rows) * 2 * D;
    Buf q0(q, qn * 4), q1(q, qn * 4), k0(q, kn * 4), k1(q, kn * 4), v(q, kn * 4);
    Buf keys0(q, cache * 2), keys1(q, cache * 2), vals0(q, cache * 2), vals1(q, cache * 2);
    Buf wq(q, D * 4), wk(q, D * 4);
    Buf x0(q, size_t(MaxM) * E * 4), x1(q, size_t(MaxM) * E * 4), n0(q, size_t(MaxM) * E * 4),
        n1(q, size_t(MaxM) * E * 4), pn(q, E * 4), an(q, E * 4);
    auto put = [&](const Buf& b, const std::vector<float>& h) { q.memcpy(b.p, h.data(), h.size() * 4); };
    auto copy = [&](const Buf& dst, const Buf& src) { q.memcpy(dst.p, src.p, src.n); };
    put(wq, random_floats(D, 0.5f));
    put(wk, random_floats(D, 0.5f));
    put(pn, random_floats(E, 0.3f));
    put(an, random_floats(E, 0.3f));
    {
        std::vector<uint16_t> junk(cache);
        for (auto& u : junk) u = uint16_t(rng() & 0x7bff);
        q.memcpy(keys0.p, junk.data(), cache * 2);
        for (auto& u : junk) u = uint16_t(rng() & 0x7bff);
        q.memcpy(vals0.p, junk.data(), cache * 2);
        q.wait_and_throw();
    }
    copy(keys1, keys0);
    copy(vals1, vals0);

    size_t checked = 0;
    int cases = 0;
    bool ok = true;
    const int layouts[3][2] = {{32, 2}, {16, 1}, {8, 1}};
    const int widths[] = {1, 2, 3, 4, 5, 8, 33, 256};
    const int positions[] = {0, 1, 127, 2047, 2048, 4095, 5000, 11999};
    for (const auto& lay : layouts)
        for (int M : widths)
            for (int pos : positions)
                for (int swa = 0; swa < 2; ++swa) {
                    const int hl = lay[0], kvl = lay[1];
                    // SWA rows are physical ring rows; include rows on both sides of cap.
                    int row0 = swa ? (pos * 7 + M) % (2 * Cap - M) : std::min(pos, Rows - M);
                    if (swa && (pos % 3 == 0)) row0 = std::max(0, Cap - M / 2 - 1);
                    put(q0, random_floats(size_t(M) * hl * D, 2.0f));
                    put(k0, random_floats(size_t(M) * kvl * D, 2.0f));
                    put(v, random_floats(size_t(M) * kvl * D, 1.0f));
                    q.wait_and_throw();
                    copy(q1, q0);
                    copy(k1, k0);
                    const float* wqp = (pos % 5 == 4) ? nullptr : wq.as<float>();
                    unfused_qk(q, q0.as<float>(), k0.as<float>(), v.as<float>(), wqp, wk.as<float>(),
                               keys0.as<sycl::half>(), vals0.as<sycl::half>(), M, hl, kvl, swa, pos, row0);
                    fused_qk(q, q1.as<float>(), k1.as<float>(), v.as<float>(), wqp, wk.as<float>(),
                             keys1.as<sycl::half>(), vals1.as<sycl::half>(), M, hl, kvl, swa, pos, row0);
                    q.wait_and_throw();
                    ok &= same(q, q0, q1, size_t(M) * hl * D * 4, "q", checked);
                    ok &= same(q, k0, k1, size_t(M) * kvl * D * 4, "k", checked);
                    ok &= same(q, keys0, keys1, cache * 2, "keys", checked);
                    ok &= same(q, vals0, vals1, cache * 2, "values", checked);
                    ++cases;
                    if (!ok) throw std::runtime_error("qk_prep mismatch M=" + std::to_string(M) + " pos=" +
                                                     std::to_string(pos) + " swa=" + std::to_string(swa));
                }
    std::printf("QK_PREP_EXACT cases=%d bytes=%zu\n", cases, checked);

    for (int M : widths)
        for (int alias = 0; alias < 2; ++alias)
            for (int last = 0; last < 2; ++last) {
                put(x0, random_floats(size_t(M) * E, 3.0f));
                put(n0, random_floats(size_t(M) * E, 0.05f * (1 + alias)));
                q.wait_and_throw();
                copy(x1, x0);
                copy(n1, n0);
                // In the graph the projection output and the next norm output share one buffer.
                Buf scratch0(q, size_t(M) * E * 4), scratch1(q, size_t(M) * E * 4);
                float* out0 = alias ? n0.as<float>() : scratch0.as<float>();
                float* out1 = alias ? n1.as<float>() : scratch1.as<float>();
                const float* w = last ? nullptr : an.as<float>();
                launch_gemma4_ple_post_norm_add_scale(q, x0.as<float>(), n0.as<float>(), pn.as<float>(), nullptr, M,
                                                      E, PostEps);
                launch_rmsnorm(q, x0.as<float>(), w, out0, M, E, Eps);
                muse::launch_post_add_rmsnorm(q, x1.as<float>(), n1.as<float>(), pn.as<float>(), PostEps, w, out1,
                                              M, E, Eps);
                q.wait_and_throw();
                ok &= same(q, x0, x1, size_t(M) * E * 4, "x", checked);
                ok &= alias ? same(q, n0, n1, size_t(M) * E * 4, "norm", checked)
                            : same(q, scratch0, scratch1, size_t(M) * E * 4, "norm", checked);
                ++cases;
                if (!ok) throw std::runtime_error("post_add_rmsnorm mismatch M=" + std::to_string(M));
            }
    std::printf("FUSED_EXACT cases=%d bytes=%zu\n", cases, checked);

    // Verify attention: one split-K launch for all rows vs the current one launch per row.
    {
        std::vector<uint16_t> kv(cache);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (auto& h : kv) h = sycl::bit_cast<uint16_t>(sycl::half(u(rng) * 2.0f));
        q.memcpy(keys0.p, kv.data(), cache * 2);
        for (auto& h : kv) h = sycl::bit_cast<uint16_t>(sycl::half(u(rng)));
        q.memcpy(vals0.p, kv.data(), cache * 2).wait_and_throw();
        Buf o0(q, size_t(8) * 32 * D * 4), o1(q, size_t(8) * 32 * D * 4);
        const float scale = 1.0f / std::sqrt(float(D));
        int attn_cases = 0;
        std::vector<int> starts{127, 128, 129, 190, 191, 192, 255, 1000, 2040, 2047, 2048, 2100, 4095, 6000, 8180};
        for (const auto& lay : layouts)
            for (int window : {2048, 0})
                for (int M = 2; M <= 8; ++M)
                    for (int p0 : starts) {
                        const int hl = lay[0], kvl = lay[1];
                        if (p0 + M > Rows) continue;
                        put(q0, random_floats(size_t(M) * hl * D, 1.0f));
                        q.memset(o0.p, 0xff, o0.n);
                        q.memset(o1.p, 0xff, o1.n);
                        for (int m = 0; m < M; ++m)
                            launch_gqa_attn_impl<false>(q, q0.as<float>() + size_t(m) * hl * D, keys0.as<sycl::half>(),
                                                        vals0.as<sycl::half>(), nullptr, nullptr, nullptr, nullptr,
                                                        o0.as<float>() + size_t(m) * hl * D, 1, p0 + m, hl, kvl, D,
                                                        scale, window);
                        const bool batched = launch_gqa_splitk_if_applicable<false>(
                            q, q0.as<float>(), keys0.as<sycl::half>(), vals0.as<sycl::half>(), nullptr, nullptr,
                            nullptr, nullptr, o1.as<float>(), M, p0, hl, kvl, D, scale, window);
                        q.wait_and_throw();
                        if (!batched) throw std::runtime_error("split-K declined M=" + std::to_string(M) + " pos=" +
                                                               std::to_string(p0));
                        ok &= same(q, o0, o1, size_t(M) * hl * D * 4, "attention", checked);
                        ++attn_cases;
                        if (!ok) throw std::runtime_error("attention mismatch M=" + std::to_string(M) + " pos=" +
                                                         std::to_string(p0) + " window=" + std::to_string(window));
                    }
        std::printf("ATTENTION_BATCH_EXACT cases=%d\n", attn_cases);
        // Launch cost of verify attention for one pass at M=4 (52 layers).
        std::vector<double> t[2];
        auto pass = [&](bool batched) {
            for (int il = 0; il < 52; ++il) {
                const int window = (il % 4) != 3 ? 2048 : 0;
                if (batched)
                    launch_gqa_splitk_if_applicable<false>(q, q0.as<float>(), keys0.as<sycl::half>(),
                                                           vals0.as<sycl::half>(), nullptr, nullptr, nullptr, nullptr,
                                                           o1.as<float>(), 4, 3000, 32, 2, D, scale, window);
                else
                    for (int m = 0; m < 4; ++m)
                        launch_gqa_attn_impl<false>(q, q0.as<float>() + size_t(m) * 32 * D, keys0.as<sycl::half>(),
                                                    vals0.as<sycl::half>(), nullptr, nullptr, nullptr, nullptr,
                                                    o0.as<float>() + size_t(m) * 32 * D, 1, 3000 + m, 32, 2, D,
                                                    scale, window);
            }
        };
        put(q0, random_floats(size_t(4) * 32 * D, 1.0f));
        for (int warm = 0; warm < 3; ++warm) {
            pass(false);
            pass(true);
        }
        q.wait_and_throw();
        for (int r = 0; r < 2 * rounds; ++r) {
            const bool b = (r % 4 == 1 || r % 4 == 2);
            const auto t0 = Clock::now();
            for (int rep = 0; rep < 10; ++rep) pass(b);
            q.wait_and_throw();
            t[b].push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 10);
        }
        for (auto& v2 : t) std::sort(v2.begin(), v2.end());
        std::printf("ATTN M=4 ctx=3000 per_row=%.3fms batched=%.3fms per pass\n", t[0][t[0].size() / 2],
                    t[1][t[1].size() / 2]);
    }

    // Launch cost of the per-pass chain (no projections or attention).
    for (int M : {1, 4}) {
        std::vector<double> t[2];
        auto pass = [&](bool fused) {
            for (int il = 0; il < 52; ++il) {
                const bool swa = (il % 4) != 3;  // 39 SWA + 13 global
                const int pos = 3000, row0 = swa ? 1000 : 3000;
                if (fused) {
                    if (il == 0) launch_rmsnorm(q, x1.as<float>(), an.as<float>(), n1.as<float>(), M, E, Eps);
                    fused_qk(q, q1.as<float>(), k1.as<float>(), v.as<float>(), wq.as<float>(), wk.as<float>(),
                             keys1.as<sycl::half>(), vals1.as<sycl::half>(), M, 32, 2, swa, pos, row0);
                    muse::launch_post_add_rmsnorm(q, x1.as<float>(), n1.as<float>(), pn.as<float>(), PostEps,
                                                  an.as<float>(), n1.as<float>(), M, E, Eps);
                    muse::launch_post_add_rmsnorm(q, x1.as<float>(), n1.as<float>(), pn.as<float>(), PostEps,
                                                  an.as<float>(), n1.as<float>(), M, E, Eps);
                } else {
                    launch_rmsnorm(q, x0.as<float>(), an.as<float>(), n0.as<float>(), M, E, Eps);
                    unfused_qk(q, q0.as<float>(), k0.as<float>(), v.as<float>(), wq.as<float>(), wk.as<float>(),
                               keys0.as<sycl::half>(), vals0.as<sycl::half>(), M, 32, 2, swa, pos, row0);
                    launch_gemma4_ple_post_norm_add_scale(q, x0.as<float>(), n0.as<float>(), pn.as<float>(),
                                                          nullptr, M, E, PostEps);
                    launch_rmsnorm(q, x0.as<float>(), an.as<float>(), n0.as<float>(), M, E, Eps);
                    launch_gemma4_ple_post_norm_add_scale(q, x0.as<float>(), n0.as<float>(), pn.as<float>(),
                                                          nullptr, M, E, PostEps);
                }
            }
        };
        for (int warm = 0; warm < 3; ++warm) {
            pass(false);
            pass(true);
        }
        q.wait_and_throw();
        for (int r = 0; r < 2 * rounds; ++r) {
            const bool fused = (r % 4 == 1 || r % 4 == 2);
            const auto t0 = Clock::now();
            for (int rep = 0; rep < 10; ++rep) pass(fused);
            q.wait_and_throw();
            t[fused].push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 10);
        }
        for (auto& v2 : t) std::sort(v2.begin(), v2.end());
        const double a = t[0][t[0].size() / 2], b = t[1][t[1].size() / 2];
        std::printf("CHAIN M=%d unfused=%.3fms fused=%.3fms saved=%.3fms per pass\n", M, a, b, a - b);
    }
    std::puts("FUSED_PROBE_PASS");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
