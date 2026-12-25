// Wave-29G (Card 4): dsv41_moe_int8::unsplit_wins (B70_DSV41_MOE_V5), the fused IQ2_S gate / up without a K split at 129 .. 300 rows,
// against Options{.v5 = false} through try_launch.
// gate: the other formats and widths keep all bits; the new case stays within relL2 1e-3 of v5 = false, has the same NaNs and
// Infs, writes no guard byte and gives the same bits on token rows and on FP16 rows. fp64: a few whole slots against FP64.
// Modes: gate | fp64 | abba (cold DRAM, one rank, token rows, whole rank pass, 4 routings) | tok (IQ2_S: token rows against FP16
// rows + QuantKernel, both with v5; without the shorter peer copy).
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
struct Rig {
    DeviceContext& d;
    sycl::queue& q;
    dp::Dsv41MoeDpasWorkspace ws;
    PageAlignedBuffer<uint8_t> stage;
    dp::Dsv41MoEDpasPreparedPlan plan;
    std::map<uint64_t, uint8_t*> banks;
    std::vector<float> hx;
    std::vector<dsv41_ep::EpRankHit> hits;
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
        hx = h;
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
    // About M hits on 64 experts, a few of them hot.
    void route(uint32_t gt, uint32_t dt, int M, uint32_t seed) {
        static const int pop[16] = {1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9, 10, 12, 15, 16, 18};
        std::mt19937 g(seed);
        std::vector<int> bag, cnt(X), t(M);
        for (int i = 0; i < X; ++i) bag.insert(bag.end(), pop[i / 4], i);
        for (int h = 0; h < M; ++h) ++cnt[bag[g() % bag.size()]];
        for (int j = 0; j < M; ++j) t[j] = j;
        hits.clear();
        for (int i = 0; i < X; ++i) {
            std::shuffle(t.begin(), t.end(), g);
            for (int j = 0; j < cnt[i]; ++j) hits.push_back({t[j], 0, (i * 37) % X, 0.125f + 0.015625f * float(j % 6)});
        }
        std::shuffle(hits.begin(), hits.end(), g);
        plan = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), int(hits.size()), M, X, ws, stage, false, dp::supports_m16(gt, dt, true, true));
    }
    bool run(uint32_t gt, uint32_t dt, int l, bool t, bool v5) {
        return i8::try_launch(q, gt, bank(gt, FF, E, l, 0), bank(gt, FF, E, l, 1), dt, bank(dt, E, FF, l, 2), nullptr, x, nullptr, y,
                              plan, X, FF, E, 10.0f, ws, true, true, scratch, cap, true, i8::Options{.v5 = v5, .tok_rows = t ? tok : nullptr});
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

// K weights of one output row (16 rows a tile), from its packed blocks.
std::vector<double> decode(const uint32_t* tiles, uint32_t t, int row, int K) {
    std::vector<double> w(static_cast<size_t>(K));
    const size_t dw = dp::detail::block_bytes(t) * 4;
    for (int b = 0; b < K / 256; ++b) {
        const uint32_t* p = tiles + size_t(b) * dw;
        hf dh;
        std::memcpy(&dh, reinterpret_cast<const uint16_t*>(p) + d_at(t) + row, 2);
        for (int ib = 0; ib < 8; ++ib)
            for (int g = 0; g < 4; ++g) {
                double* o = &w[size_t(b * 256 + ib * 32 + g * 8)];
                uint32_t sg = 0;
                uint64_t mag = 0;
                double sc = 0;
                if (t == GGML_IQ2_S) {
                    mag = iquant_detail::iq2s_grid[((p[ib * 16 + row] >> (8 * g)) & 255) | (((p[256 + ib / 4 * 16 + row] >> (8 * (ib % 4) + 2 * g)) & 3) << 8)];
                    sg = (p[128 + ib * 16 + row] >> (8 * g)) & 255;
                    sc = 0.5 + ((p[288 + ib / 4 * 16 + row] >> (8 * (ib % 4) + 4 * (g / 2))) & 15);
                } else {   // IQ2_XXS
                    const uint32_t sv = p[128 + ib * 16 + row];
                    mag = iquant_detail::iq2xxs_grid[(p[ib * 16 + row] >> (8 * g)) & 255];
                    sg = (sv >> (7 * g)) & 127;
                    sg |= uint32_t(__builtin_parity(sg)) << 7;
                    sc = 0.5 + (sv >> 28);
                }
                for (int k = 0; k < 8; ++k)
                    o[k] = double(float(dh)) * sc * 0.25 * double((mag >> (8 * k)) & 255) * ((sg >> k & 1) ? -1 : 1);
            }
    }
    return w;
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    if (mode != "gate" && mode != "fp64" && mode != "abba" && mode != "tok") { printf("unknown mode %s\n", mode.c_str()); return 2; }
    DeviceContext dc(sycl::device(sycl::gpu_selector_v), 4);
    Rig r(dc);
    auto& q = r.q;
    const std::pair<uint32_t, uint32_t> fmts[] = {{GGML_IQ1_S, GGML_IQ2_XS}, {GGML_IQ1_S, GGML_IQ2_XXS}, {GGML_IQ2_S, GGML_IQ2_S},
                                                  {GGML_IQ2_S, GGML_IQ3_XXS}, {GGML_IQ2_XXS, GGML_IQ2_S}, {GGML_IQ2_XXS, GGML_IQ2_XXS}};
    if (mode == "gate") {
        int cases = 0, fails = 0;
        double worst = 0;
        const auto expect = [&](bool ok, const char* what, uint32_t gt, uint32_t dt, int M) {
            ++cases;
            if (!ok) { ++fails; printf("FAIL %s %s/%s M=%d\n", what, nm(gt), nm(dt), M); }
        };
        for (int special = 0; special < 2; ++special) {
            r.input(special != 0);
            for (auto [gt, dt] : fmts)
                for (int M : {24, 32, 128, 129, 160, 193, 194, 224, 256, 299, 300, 301})
                    for (uint32_t seed : {3u, 4u}) {
                        r.route(gt, dt, M, seed);
                        must(!r.plan.use_inline, "inline plan");
                        const size_t bytes = (size_t(r.plan.n_hits) + 8) * E * 2;
                        const auto out = [&](bool t, bool v5) {
                            q.memset(r.y, 0x55, bytes);
                            must(r.run(gt, dt, 0, t, v5), "declined");
                            return r.read();
                        };
                        const bool moved = M >= 129 && M <= 300 && gt == GGML_IQ2_S && r.plan.n_tiles_9to16 == 0;
                        const auto old = out(false, false), a = out(false, true);
                        expect(std::all_of(a.end() - 4 * E, a.end(), [](uint32_t v) { return v == 0x55555555u; }), "guard", gt, dt, M);
                        if (i8::tok_wins(gt, dt, r.plan, true, {})) expect(out(true, true) == a, "token rows", gt, dt, M);
                        if (!moved) { expect(a == old, "unchanged bits", gt, dt, M); continue; }
                        std::vector<hf> u(old.size() * 2), v(u.size());
                        std::memcpy(u.data(), old.data(), old.size() * 4);
                        std::memcpy(v.data(), a.data(), a.size() * 4);
                        double e = 0, n = 0;
                        bool same = true;
                        for (size_t i = 0; i < u.size() - size_t(8) * E; ++i) {
                            const double x = double(float(u[i])), y = double(float(v[i]));
                            same &= std::isnan(x) == std::isnan(y) && std::isinf(x) == std::isinf(y);
                            if (std::isfinite(x) && std::isfinite(y)) { e += (x - y) * (x - y); n += x * x; }
                        }
                        const double rel = std::sqrt(e / n);
                        worst = std::max(worst, rel);
                        expect(same, "NaN / Inf places", gt, dt, M);
                        expect(rel <= 1e-3, "relL2", gt, dt, M);
                    }
        }
        printf("%s moe v5: %d checks, %d failed, worst relL2 to v5 = false %.2e\n", fails ? "FAILED" : "OK", cases, fails, worst);
        return fails != 0;
    }
    if (mode == "fp64") {
        r.input(false);
        const auto host = [&](const uint8_t* p, size_t n) { std::vector<uint32_t> v(n / 4); q.wait(); q.memcpy(v.data(), p, n).wait(); return v; };
        bool ok = true;
        for (uint32_t gt : {uint32_t(GGML_IQ2_S)})
            for (int M : {129, 194, 256}) {
                const uint32_t dt = GGML_IQ2_S;
                r.route(gt, dt, M, 3);
                std::vector<hf> y[2];
                for (int v5 = 0; v5 < 2; ++v5) {
                    q.memset(r.y, 0x55, (size_t(r.plan.n_hits) + 8) * E * 2);
                    must(r.run(gt, dt, 0, true, v5 != 0), "declined");
                    const auto o = r.read();
                    y[v5].resize(o.size() * 2);
                    std::memcpy(y[v5].data(), o.data(), o.size() * 4);
                }
                double e[2] = {}, n = 0;
                const size_t gb = dp::detail::block_bytes(gt) * 16 * (E / 256), db = dp::detail::block_bytes(dt) * 16 * (FF / 256);
                for (int slot = 1; slot < int(r.hits.size()); slot += int(r.hits.size()) / 3) {
                    const auto& h = r.hits[size_t(slot)];
                    const float* x = &r.hx[size_t(h.token_idx) * E];
                    const auto wg = host(r.bank(gt, FF, E, 0, 0) + size_t(h.local_expert) * (FF / 16) * gb, (FF / 16) * gb);
                    const auto wu = host(r.bank(gt, FF, E, 0, 1) + size_t(h.local_expert) * (FF / 16) * gb, (FF / 16) * gb);
                    const auto wd = host(r.bank(dt, E, FF, 0, 2) + size_t(h.local_expert) * (E / 16) * db, (E / 16) * db);
                    std::vector<double> act(FF);
                    for (int f = 0; f < FF; ++f) {
                        const auto a = decode(wg.data() + size_t(f / 16) * gb / 4, gt, f % 16, E), b = decode(wu.data() + size_t(f / 16) * gb / 4, gt, f % 16, E);
                        double g = 0, u = 0;
                        for (int k = 0; k < E; ++k) { const double xv = double(float(hf(x[k]))); g += a[size_t(k)] * xv; u += b[size_t(k)] * xv; }
                        g = std::min(g, 10.0);
                        act[size_t(f)] = g / (1.0 + std::exp(-g)) * std::clamp(u, -10.0, 10.0);
                    }
                    for (int c = 7; c < E; c += 40) {
                        const auto w = decode(wd.data() + size_t(c / 16) * db / 4, dt, c % 16, FF);
                        double s = 0;
                        for (int k = 0; k < FF; ++k) s += w[size_t(k)] * act[size_t(k)];
                        s *= double(h.weight);
                        n += s * s;
                        for (int v = 0; v < 2; ++v) { const double d = double(float(y[v][size_t(slot) * E + size_t(c)])) - s; e[v] += d * d; }
                    }
                }
                const double a = std::sqrt(e[0] / n), b = std::sqrt(e[1] / n);
                ok &= b <= 0.03 && b <= a * 1.02;
                printf("fp64 %-7s M=%-3d whole pass relL2: v5=0 %.4e  v5=1 %.4e\n", nm(gt), M, a, b);
            }
        printf("%s fp64\n", ok ? "OK" : "FAILED");
        return !ok;
    }
    r.input(false);
    for (auto [gt, dt] : fmts) {
        const bool tok = mode == "tok";
        if (gt != GGML_IQ2_S) continue;
        for (int M : {129, 160, 194, 224, 256, 300}) {
            if (tok && M != 194 && M != 256) continue;
            std::vector<double> ratio, base;
            for (uint32_t seed : {3u, 101u, 303u, 505u}) {
                r.route(gt, dt, M, seed);
                if (!i8::tok_wins(gt, dt, r.plan, true, {})) continue;
                const auto us = [&](bool now) {   // the banks of four layers are far larger than the L2
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int l = 0; l < L; ++l) must(r.run(gt, dt, l, now || !tok, now || tok), "declined");
                    q.wait_and_throw();
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
                };
                std::vector<double> a, b;
                us(false); us(true);
                for (int k = 0; k < 6; ++k) { a.push_back(us(false)); b.push_back(us(true)); b.push_back(us(true)); a.push_back(us(false)); }
                ratio.push_back(med(a) / med(b));
                base.push_back(med(a));
            }
            if (ratio.empty()) { printf("%-7s/%-7s M=%-3d declined\n", nm(gt), nm(dt), M); continue; }
            printf("%-7s/%-7s M=%-3d %7.1f us, %s %.3fx (%.3f .. %.3f over %zu routings)\n", nm(gt), nm(dt), M, med(base), tok ? "token rows" : "v5", med(ratio),
                   *std::min_element(ratio.begin(), ratio.end()), *std::max_element(ratio.begin(), ratio.end()), ratio.size());
            fflush(stdout);
        }
    }
    return 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
