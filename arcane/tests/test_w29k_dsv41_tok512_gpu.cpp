// Wave-29K (Card 4): the token rows of B70_DSV41_TOK_ROWS_512 (301 .. 512 rows and every plan with tiles of 16 rows, IQ1_S / IQ2_S
// gate / up; IQ2_XXS must stay as it was) against the FP16 rows + QuantKernel, through dsv41_moe_int8::try_launch.
// Modes: gate (whole output and guard bit for bit, relL2, gating rules, IQ2_XS never on tiles of 16 rows) | abba (cold DRAM, one
// rank, without the peer copy; also with the whole owner export charged to this one rank).
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include "device.hpp"
#include "dsv41_ep.hpp"
#include "deepseek41_moe_int8_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace b70;
namespace dp = b70::dsv41_moe_dpas;
namespace i8 = b70::dsv41_moe_int8;
using hf = sycl::half;
namespace {
constexpr int E = i8::kE, FF = i8::kFF, X = 64, L = 4, MaxM = 512, MaxHits = 3072;
void must(bool ok, const char* m) { if (!ok) throw std::runtime_error(m); }
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
const char* nm(uint32_t t) { return t == GGML_IQ1_S ? "IQ1_S" : t == GGML_IQ2_S ? "IQ2_S" : t == GGML_IQ2_XS ? "IQ2_XS" : t == GGML_IQ2_XXS ? "IQ2_XXS" : "IQ3_XXS"; }
// Random codes; the 16 column scales at half-word d_at(t) of every block are finite.
size_t d_at(uint32_t t) { return t == GGML_IQ1_S ? iq12_moe_dpas::kIq1sOffDHw : t == GGML_IQ2_S ? iq12_moe_dpas::kIq2sOffDHw : t == GGML_IQ2_XS ? iq12_moe_dpas::kIq2xsOffDHw
                               : t == GGML_IQ2_XXS ? iq12_moe_dpas::kIq2xxsOffDHw : iq3_moe_dpas::kIq3xxsOffDHw; }
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int experts = 43;   // that share the hits: a rank holds 256 / 6
struct Rig {
    DeviceContext& d;
    sycl::queue& q;
    dp::Dsv41MoeDpasWorkspace ws;
    PageAlignedBuffer<uint8_t> stage;
    dp::Dsv41MoEDpasPreparedPlan plan;
    std::map<uint64_t, uint8_t*> banks;
    float *xf = d.alloc_dev<float>(size_t(MaxM) * E);
    hf *x = d.alloc_dev<hf>(size_t(MaxM) * E), *y = d.alloc_dev<hf>(size_t(MaxHits) * E);
    uint8_t *tok = d.alloc_dev<uint8_t>(MaxM * i8::kTokRow), *scratch = d.alloc_dev<uint8_t>(cap);
    static constexpr size_t cap = size_t(MaxM) * 6 * FF * 4;
    explicit Rig(DeviceContext& dc) : d(dc), q(dc.q) { ws.allocate(&d, MaxM, MaxHits, E, FF); }
    void input(bool special) {
        std::vector<float> h(size_t(MaxM) * E);
        std::mt19937 g(11);
        std::normal_distribution<float> n(0, 1);
        for (auto& v : h) v = n(g);
        const float sp[] = {NAN, INFINITY, -INFINITY, 1e30f, 65504.f, 65520.f, 6e-8f, -0.0f, 60.f, 6.1e-5f};
        if (special)
            for (int m = 0; m < MaxM; m += 3) {
                h[size_t(m) * E + g() % E] = sp[g() % 10];
                std::fill_n(&h[size_t(m) * E + g() % 160 * 32], 32, 0.f);
            }
        q.memcpy(xf, h.data(), h.size() * 4).wait();
        i8::launch_export(q, xf, tok, x, MaxM).wait();
    }
    const uint8_t* bank(uint32_t t, int N, int K, int l, int part) {
        auto& p = banks[uint64_t(t) << 32 | uint32_t(l * 8 + part)];
        if (!p) {
            const size_t bb = dp::detail::block_bytes(t) * 16, n = size_t(X) * (K / 256) * (N / 16) * bb, at = d_at(t);
            p = d.alloc_dev<uint8_t>(n);
            auto* w = reinterpret_cast<uint32_t*>(p);
            const uint32_t seed = uint32_t(l * 977 + part * 31) + t;
            q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { w[i] = mix(uint32_t(i) * 0x9E3779B9u ^ seed); });
            auto* s = reinterpret_cast<hf*>(p);
            const float base = t == GGML_IQ1_S ? 4e-3f : 1e-3f;
            q.parallel_for(sycl::range<2>(n / bb, 16), [=](sycl::id<2> i) {
                s[i[0] * (bb / 2) + at + i[1]] = hf(base * (0.5f + float(mix(uint32_t(i[0] * 16 + i[1]) ^ seed) & 0xfff) / 4096.f)); }).wait();
        }
        return p;
    }
    // About M hits, a few experts hot.
    void route(uint32_t gt, uint32_t dt, int M, uint32_t seed) {
        static const int pop[16] = {1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9, 10, 12, 15, 16, 18};
        std::mt19937 g(seed);
        std::vector<int> bag, cnt(X), t(M);
        for (int i = 0; i < experts; ++i) bag.insert(bag.end(), pop[i * 16 / experts], i);
        for (int h = 0; h < M; ++h) ++cnt[bag[g() % bag.size()]];
        for (int j = 0; j < M; ++j) t[j] = j;
        std::vector<dsv41_ep::EpRankHit> hits;
        for (int i = 0; i < X; ++i) {
            std::shuffle(t.begin(), t.end(), g);
            for (int j = 0; j < cnt[i]; ++j) hits.push_back({t[j], 0, (i * 37) % X, 0.125f + 0.015625f * float(j % 6)});
        }
        std::shuffle(hits.begin(), hits.end(), g);
        plan = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), int(hits.size()), M, X, ws, stage, false, dp::supports_m16(gt, dt, true, true));
    }
    bool run(uint32_t gt, uint32_t dt, int l, bool t, bool on = true) {
        return i8::try_launch(q, gt, bank(gt, FF, E, l, 0), bank(gt, FF, E, l, 1), dt, bank(dt, E, FF, l, 2), nullptr, x, nullptr, y,
                              plan, X, FF, E, 10.0f, ws, true, true, scratch, cap, true, i8::Options{.tok512 = on, .tok_rows = t ? tok : nullptr});
    }
    std::vector<uint32_t> read() {   // twice: a copy-out right after a kernel was once stale
        q.wait();
        std::vector<uint32_t> a((size_t(plan.n_hits) + 8) * E / 2), b(a.size());
        q.memcpy(a.data(), y, a.size() * 4).wait();
        q.memcpy(b.data(), y, b.size() * 4).wait();
        must(a == b, "unstable copy-out");
        return b;
    }
};
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    if (mode != "gate" && mode != "abba") { printf("unknown mode %s\n", mode.c_str()); return 2; }
    DeviceContext dc(sycl::device(sycl::gpu_selector_v), 4);
    Rig r(dc);
    auto& q = r.q;
    const std::pair<uint32_t, uint32_t> fmts[] = {{GGML_IQ1_S, GGML_IQ2_XXS}, {GGML_IQ1_S, GGML_IQ2_S}, {GGML_IQ1_S, GGML_IQ3_XXS},
                                                  {GGML_IQ2_XXS, GGML_IQ2_XXS}, {GGML_IQ2_XXS, GGML_IQ2_S}, {GGML_IQ2_XXS, GGML_IQ3_XXS},
                                                  {GGML_IQ2_S, GGML_IQ2_S}, {GGML_IQ2_S, GGML_IQ3_XXS},
                                                  {GGML_IQ1_S, GGML_IQ2_XS}, {GGML_IQ2_XXS, GGML_IQ2_XS}};
    if (mode == "gate") {
        int cases = 0, fails = 0, tall_runs = 0, xs_tall = 0;
        const auto expect = [&](bool ok, const char* what, uint32_t gt, uint32_t dt, int M) {
            ++cases;
            if (!ok) { ++fails; printf("FAIL %s %s/%s M=%d tall=%d\n", what, nm(gt), nm(dt), M, r.plan.n_tiles_9to16); }
        };
        for (int special = 0; special < 2; ++special) {
            r.input(special != 0);
            for (auto [gt, dt] : fmts) {
                double worst = 0, worst_abs = 0;
                int runs = 0, exact = 0;
                for (int M : {32, 128, 194, 256, 300, 301, 320, 384, 448, 512})
                    for (uint32_t seed : {3u, 4u, 5u}) {
                        experts = seed == 4 ? 43 : X;   // 64: fewer tiles of 16 rows
                        r.route(gt, dt, M, seed);
                        must(!r.plan.use_inline, "inline plan");
                        const bool xs = dt == GGML_IQ2_XS, tall = r.plan.n_tiles_9to16 > 0;
                        const i8::Options on{}, off{.tok512 = false}, off300{.tok300 = false};
                        const bool before = M <= 300 && !tall, want = xs || gt == GGML_IQ2_XXS ? before : true;
                        expect(i8::tok_formats(gt, dt, M, true, on) == (M <= (xs || gt == GGML_IQ2_XXS ? 300 : 512)) &&
                               i8::tok_formats(gt, dt, M, true, off) == (M <= 300), "formats", gt, dt, M);
                        expect(i8::tok_wins(gt, dt, r.plan, true, on) == want && i8::tok_wins(gt, dt, r.plan, true, off) == before, "wins", gt, dt, M);
                        expect(i8::tok_wins(gt, dt, r.plan, true, off300) == (before && (M <= 128 || gt == GGML_IQ2_XXS)), "wins without tok300", gt, dt, M);
                        const size_t bytes = (size_t(r.plan.n_hits) + 8) * E * 2;
                        for (bool opt : {true, false}) {   // declined: nothing queued
                            if (i8::tok_wins(gt, dt, r.plan, true, opt ? on : off)) continue;
                            q.memset(r.y, 0x55, bytes);
                            const bool ran = r.run(gt, dt, 0, true, opt);
                            const auto a = r.read();
                            expect(!ran && std::all_of(a.begin(), a.end(), [](uint32_t v) { return v == 0x55555555u; }), "declined but ran", gt, dt, M);
                        }
                        q.memset(r.y, 0x55, bytes);
                        q.memset(r.y, 0x11, bytes - size_t(8) * E * 2);
                        const bool ref = r.run(gt, dt, 0, false);   // an IQ2_XS down is FP16 above
                        expect(ref, "reference", gt, dt, M);
                        const auto b = r.read();
                        if (xs && tall) ++xs_tall;
                        if (!want) continue;
                        q.memset(r.y, 0x55, bytes);
                        q.memset(r.y, 0x22, bytes - size_t(8) * E * 2);
                        expect(r.run(gt, dt, 0, true), "launch", gt, dt, M);
                        const auto a = r.read();
                        expect(std::all_of(a.end() - 4 * E, a.end(), [](uint32_t v) { return v == 0x55555555u; }), "guard", gt, dt, M);
                        expect(a == b, special ? "bits, special rows" : "bits", gt, dt, M);
                        std::vector<hf> u(a.size() * 2), v(b.size() * 2);
                        std::memcpy(u.data(), a.data(), a.size() * 4);
                        std::memcpy(v.data(), b.data(), b.size() * 4);
                        double e = 0, n = 0;
                        size_t finite = 0;
                        for (size_t i = 0; i < u.size() - size_t(8) * E; ++i) {
                            const double x = double(float(u[i])), y = double(float(v[i]));
                            if (!std::isfinite(x) || !std::isfinite(y)) continue;
                            ++finite;
                            e += (x - y) * (x - y);
                            n += y * y;
                            worst_abs = std::max(worst_abs, std::abs(x - y));
                        }
                        expect(n > 0 && finite > (u.size() - size_t(8) * E) / 2, "vacuous reference", gt, dt, M);
                        worst = std::max(worst, std::sqrt(e / n));
                        ++runs;
                        exact += a == b;
                        tall_runs += tall;
                    }
                printf("%-7s/%-7s %s: %d of %d runs with equal bits, relL2 %.2e, max_abs %.2e\n", nm(gt), nm(dt), special ? "special rows" : "normal rows ",
                       exact, runs, worst, worst_abs);
                fflush(stdout);
            }
        }
        expect(tall_runs > 0, "no plan with tiles of 16 rows", 0, 0, 0);
        expect(xs_tall > 0, "no IQ2_XS plan with tiles of 16 rows", 0, 0, 0);
        printf("%s token rows 512: %d checks, %d failed, %d runs with tiles of 16 rows, %d IQ2_XS plans declined\n", fails ? "FAILED" : "OK", cases, fails, tall_runs, xs_tall);
        return fails != 0;
    }
    {
        int parsed = 43;
        if (argc > 2) {
            char* end = nullptr;
            const long v = std::strtol(argv[2], &end, 10);
            if (end && *end == '\0' && end != argv[2]) parsed = int(std::clamp<long>(v, 8, X));
        }
        experts = parsed;
    }
    r.input(false);
    for (auto [gt, dt] : fmts) {
        if (dt == GGML_IQ2_XS || (argc > 3 && dt != (gt == GGML_IQ2_S ? GGML_IQ2_S : GGML_IQ2_XXS))) continue;
        for (int M : {301, 320, 384, 448, 512}) {
            std::vector<double> rank, full, base;
            int tall = 0;
            for (uint32_t seed : {3u, 101u, 303u, 505u}) {
                r.route(gt, dt, M, seed);
                if (!i8::tok_wins(gt, dt, r.plan, true, {})) continue;
                tall += r.plan.n_tiles_9to16;
                const auto us = [&](bool t, bool with_export) {   // the banks of four layers are far larger than the L2
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int l = 0; l < L; ++l) {   // no copy from the owner in either
                        if (with_export) i8::launch_export(q, r.xf, r.tok, r.x, M);
                        must(r.run(gt, dt, l, t), "declined");
                    }
                    q.wait_and_throw();
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
                };
                for (bool ex : {false, true}) {
                    std::vector<double> a, b;
                    us(false, false); us(true, ex);
                    for (int k = 0; k < 6; ++k) { a.push_back(us(false, false)); b.push_back(us(true, ex)); b.push_back(us(true, ex)); a.push_back(us(false, false)); }
                    (ex ? full : rank).push_back(med(a) / med(b));
                    if (!ex) base.push_back(med(a));
                }
            }
            if (rank.empty()) { printf("%-7s/%-7s M=%-3d SKIPPED: stays on FP16 rows\n", nm(gt), nm(dt), M); continue; }
            const auto [lo, hi] = std::minmax_element(rank.begin(), rank.end());
            double mr = 0, mf = 0;
            for (size_t i = 0; i < rank.size(); ++i) mr += rank[i] / double(rank.size()), mf += full[i] / double(full.size());
            printf("%-7s/%-7s M=%-3d tall=%-2d %7.1f us, token rows %.3fx (%.3f .. %.3f), with the export %.3fx\n", nm(gt), nm(dt), M, tall / 4, med(base), mr, *lo, *hi, mf);
            fflush(stdout);
        }
    }
    return 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
