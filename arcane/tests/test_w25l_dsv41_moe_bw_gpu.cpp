// Wave-25L Track A: Card-4 cold-DRAM GateUp / DownScale / E2E weight bandwidth of the s32 EP routed MoE.
// Realistic EP6 per-rank loads (same histograms as Wave-25K): M=16 (16 hits / 14 tiles), M=32 (32 / 24),
// M=64 (64 / 40), heavy 1-2 hit tail; E=5120, FF=2304; IQ2_XXS, IQ1_M, IQ1_S, IQ2_XS.
// Each sample: 256 MiB memset flush, prepare (pack + async H2D) + launch, wait. GPU times come from the
// kernel events (B70_PROF queue profiling): GateUp span, DownScale span, E2E = first GU start .. last DN end.
// Weight bytes = n_tiles * (2 * gate/up expert bytes) and n_tiles * down expert bytes (every tile re-reads its
// expert's full matrices). ABBA vs the Wave-25K graph rule (use_slm_a = M >= 16, graph rc4), median of 24.
// Variants (Dsv41MoeDpasWorkspace::s32_bw):
//   dec    : s32_bw=1, use_slm_a=false, rc4 -> Wave-20T uniform WG_K=4 GateUp lifted to M <= 64
//   hyb    : s32_bw=2, use_slm_a=true       -> 1-2 hit tiles non-SLM-A RC2 WG_K=4 GateUp, rest SLM-A
//   dn_nt1 : w20w_fast_pf=false              -> SLM-A DownScale NT=1 instead of NT=2 (DownScale lever check)
// Parity vs the baseline FP16 combine rows: 0-ULP, or max_abs <= 1e-3 and cos >= 0.99999; exits 1 otherwise.
// icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -Wno-overriding-option
//      -fsycl-targets=intel_gpu_bmg_g31 -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders
//      -Iarcane/include/kernels/{dpas,moe,attention,ssm,norm_hc,quant,sampling} (each as its own -I)
//      -DTEST_GPU_MODE arcane/tests/test_w25l_dsv41_moe_bw_gpu.cpp -o /mnt/fast-ai/tmp/w25l_a/moe_bw_gpu
// ONEAPI_DEVICE_SELECTOR=level_zero:4 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 timeout 900 /mnt/fast-ai/tmp/w25l_a/moe_bw_gpu
// (system NEO only; see test_w25k_dsv41_s32_ep_moe_gpu.cpp for the NEO 26.44 abort.)
// Wave-25L result (2026-12-21, Card 4, 373 kernels 0 spills, parity 0 failures): at M=32 GateUp and DownScale
// both run ~255-345 GB/s (IQ2_XXS 330 / 335), so neither pass is the lone bottleneck. Every lever lost at M=32:
// dec 0.83-0.92x, hyb 0.79-0.89x, dn_nt1 0.96-0.98x; M=64 all <= 1.0x. Weight loads already use L1 streaming
// (load_stream_cached). Nothing wired: deepseek41_graph.hpp keeps the Wave-25K dispatch (s32_bw stays 0).
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <functional>
#include <cmath>

namespace {
using namespace b70;
namespace dp = b70::dsv41_moe_dpas;
namespace d = dp::detail;
using Hit = dsv41_ep::EpRankHit;
using hf = sycl::half;
constexpr int experts = 64;
constexpr int E = 5120, FF = 2304;
int checks = 0;

void check(bool ok, const char* message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}

// Per-rank hit-count histograms (count per active expert).
std::vector<int> counts_for(int m) {
    std::vector<int> c;
    auto add = [&](int n, int v) { for (int i = 0; i < n; ++i) c.push_back(v); };
    if (m == 16) { add(12, 1); add(2, 2); }                                   // 16 hits, 14 tiles
    else if (m == 32) { add(19, 1); add(3, 2); add(1, 3); add(1, 4); }        // 32 hits, 24 tiles
    else { add(25, 1); add(8, 2); add(5, 3); add(2, 4); }                     // 64 hits, 40 tiles
    return c;
}

std::vector<Hit> routes(int m, int draw) {
    const auto c = counts_for(m);
    std::mt19937 rng(7 + 131 * m + draw);
    std::vector<int> ids(experts);
    for (int i = 0; i < experts; ++i) ids[size_t(i)] = i;
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<Hit> hits;
    int t = 0;
    for (size_t e = 0; e < c.size(); ++e)
        for (int i = 0; i < c[e]; ++i) {
            hits.push_back({t % m, 0, ids[e], 0.0625f + 0.03125f * float(rng() % 7)});
            ++t;
        }
    // Graph order is slot (token-major) order.
    std::stable_sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.token_idx < b.token_idx; });
    for (size_t j = 0; j < hits.size(); ++j) hits[j].slot_idx = int(j % dsv41_ep::kTopK);
    check(int(hits.size()) == m, "route shape");
    return hits;
}

#ifdef TEST_GPU_MODE
uint8_t* flush_buf = nullptr;
constexpr size_t kFlush = 256ull << 20;
int last_gu_launches = 0;   // GateUp launches of the newest Bench::run

const char* tname(uint32_t t) {
    switch (t) {
    case GGML_IQ1_S: return "IQ1_S"; case GGML_IQ1_M: return "IQ1_M"; case GGML_IQ2_XXS: return "IQ2_XXS";
    default: return "IQ2_XS";
    }
}

struct T { double gu = 0, dn = 0, e2e = 0, wall = 0; int ngu = 0, ndn = 0; };

T sample(sycl::queue& q, const std::function<void()>& run) {
    q.memset(flush_buf, 0x5a, kFlush).wait_and_throw();
    ProfAccum acc("w25l", true);
    T t;
    {
        ScopedProfSink sink(&acc, "w25l_moe");
        const auto h0 = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        t.wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count();
    }
    t.ngu = last_gu_launches;
    t.ndn = int(acc.pending.size()) - t.ngu;
    check(t.ngu >= 1 && t.ndn >= 1, "event split");
    auto st = [&](size_t i) { return double(acc.pending[i].ev.get_profiling_info<sycl::info::event_profiling::command_start>()); };
    auto en = [&](size_t i) { return double(acc.pending[i].ev.get_profiling_info<sycl::info::event_profiling::command_end>()); };
    double g0 = 1e300, g1 = 0, d0 = 1e300, d1 = 0;
    for (size_t i = 0; i < acc.pending.size(); ++i) {
        if (int(i) < t.ngu) { g0 = std::min(g0, st(i)); g1 = std::max(g1, en(i)); }
        else                { d0 = std::min(d0, st(i)); d1 = std::max(d1, en(i)); }
    }
    t.gu = (g1 - g0) * 1e-3; t.dn = (d1 - d0) * 1e-3; t.e2e = (d1 - g0) * 1e-3;
    return t;
}

double med(std::vector<double> v) { std::sort(v.begin(), v.end()); const size_t n = v.size(); return (v[n / 2 - 1] + v[n / 2]) / 2; }
struct Med { double gu, dn, e2e, wall; int ngu, ndn; };
Med medof(const std::vector<T>& v) {
    std::vector<double> a, b, c, d;
    for (auto& t : v) { a.push_back(t.gu); b.push_back(t.dn); c.push_back(t.e2e); d.push_back(t.wall); }
    return {med(a), med(b), med(c), med(d), v[0].ngu, v[0].ndn};
}

void abba(sycl::queue& q, const std::function<void()>& a, const std::function<void()>& b, Med& ma, Med& mb) {
    for (int i = 0; i < 3; ++i) { a(); b(); }
    q.wait_and_throw();
    constexpr int N = 24;
    std::vector<T> x, y;
    for (int i = 0; i < N; i += 2) {
        x.push_back(sample(q, a)); y.push_back(sample(q, b)); y.push_back(sample(q, b)); x.push_back(sample(q, a));
    }
    ma = medof(x); mb = medof(y);
}

struct Row {
    const char* fmt; int m; int tiles; const char* var; Med b, v; double gu_mb, dn_mb; const char* parity; double maxabs, cosv;
};
std::vector<Row> rows;
int failures = 0;

template<uint32_t WT>
struct Fixture {
    static constexpr size_t dw = size_t(E / 256) * FF * d::block_bytes(WT) / 4;
    static constexpr size_t dw_dn = size_t(FF / 256) * E * d::block_bytes(WT) / 4;
    DeviceContext& dev;
    sycl::queue& q;
    dp::Dsv41MoeDpasWorkspace ws;
    PageAlignedBuffer<uint8_t> stage;
    uint32_t *gate, *up, *down;
    hf *xh, *yh;
    const char* name = tname(WT);

    explicit Fixture(DeviceContext& device) : dev(device), q(dev.q) {
        ws.allocate(&dev, 64, 64, E, FF);
        stage.resize(128 << 10);
        xh = dev.alloc_dev<hf>(64 * E);
        yh = dev.alloc_dev<hf>(64 * E);
        std::mt19937 rng(149 + WT);
        std::vector<hf> x(64 * E);
        for (auto& a : x) a = hf(std::uniform_real_distribution<float>(-0.25f, 0.25f)(rng));
        q.memcpy(xh, x.data(), x.size() * sizeof(hf)).wait_and_throw();
        auto weights = [&](size_t per) {
            std::vector<uint32_t> bank(per * experts);
            for (auto& v : bank) v = rng();
            for (size_t i = 0; i < bank.size(); i += d::tile_dw<WT>()) {
                if constexpr (WT == GGML_IQ1_M) {
                    for (int j = 0; j < 16; ++j) {
                        auto& hi = bank[i + iq12_moe_dpas::kIq1mOffScalesDw + 16 + j];
                        hi = (hi & 0x0fff3fffu) | 0x20000000u;
                    }
                } else {
                    size_t off_hw = 0;
                    if constexpr (WT == GGML_IQ1_S) off_hw = iq12_moe_dpas::kIq1sOffDHw;
                    else if constexpr (WT == GGML_IQ2_XXS) off_hw = iq12_moe_dpas::kIq2xxsOffDHw;
                    else off_hw = iq12_moe_dpas::kIq2xsOffDHw;
                    for (int j = 0; j < 8; ++j) {
                        auto& v = bank[i + off_hw / 2 + j];
                        v = (v & 0x03ff03ffu) | 0x10001000u;
                    }
                }
            }
            auto* dst = dev.alloc_dev<uint32_t>(bank.size());
            q.memcpy(dst, bank.data(), bank.size() * 4).wait_and_throw();
            return dst;
        };
        gate = weights(dw); up = weights(dw); down = weights(dw_dn);
    }

    static const uint8_t* bytes(const void* v) { return reinterpret_cast<const uint8_t*>(v); }

    bool graph_rc4(bool slm) const {
        const bool m16_ok = dp::supports_m16(WT, WT, slm, ws.m16_all);
        const bool iq1_rc4_ok = slm && ws.packed_lut && dp::is_iq1(WT);
        return iq1_rc4_ok || (ws.m16_all && m16_ok);
    }

    struct Cfg { int s32_bw; bool slm; bool rc4; bool nt2; };
    void run(const std::vector<Hit>& h, int m, Cfg c) {
        ws.s32_bw = c.s32_bw;
        ws.w20w_fast_pf = c.nt2;
        auto p = dp::prepare_dsv41_routed_moe_dpas_meta(q, h.data(), int(h.size()), m, experts, ws, stage, true,
                                                        dp::supports_m16(WT, WT, c.slm, ws.m16_all));
        check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up), WT, bytes(down),
            nullptr, nullptr, nullptr, p, experts, FF, E, 10.0f, ws, xh, c.slm, c.rc4, yh, &last_gu_launches), "launch");
    }

    std::vector<hf> out(int m, const std::function<void()>& fn) {
        q.memset(yh, 0xff, size_t(m) * E * sizeof(hf)).wait_and_throw();
        fn();
        q.wait_and_throw();
        std::vector<hf> v(size_t(m) * E);
        q.memcpy(v.data(), yh, v.size() * sizeof(hf)).wait_and_throw();
        return v;
    }

    void go() {
        const bool nt2_default = ws.w20w_fast_pf;
        const char* only_m = std::getenv("W25L_M");
        for (int m : {16, 32, 64}) {
            if (only_m && std::atoi(only_m) != m) { std::printf("SKIPPED %s M=%d (W25L_M)\n", name, m); continue; }
            const auto h = routes(m, 0);
            PageAlignedBuffer<uint8_t> tmp;
            const auto shape = dp::pack_dsv41_moe_meta(h.data(), m, m, experts, tmp, false);
            const auto shape2 = dp::pack_dsv41_moe_meta(h.data(), m, m, experts, tmp, false, false, true);
            const double gu_mb = double(shape.n_tiles) * 2.0 * double(dw) * 4.0 / 1e6;
            const double dn_mb = double(shape.n_tiles) * double(dw_dn) * 4.0 / 1e6;
            const Cfg base_c{0, true, graph_rc4(true), nt2_default};
            auto base = [&] { run(h, m, base_c); };
            const auto ref = out(m, base);
            struct V { const char* n; Cfg c; };
            std::vector<V> vars = {
                {"dec", {1, false, true, nt2_default}},
                {"hyb", {2, true, graph_rc4(true), nt2_default}},
                {"dn_nt1", {0, true, graph_rc4(true), !nt2_default}},
            };
            for (auto& v : vars) {
                const Cfg c = v.c;
                std::function<void()> f = [&, c] { run(h, m, c); };
                const auto got = out(m, f);
                const bool same = std::memcmp(ref.data(), got.data(), ref.size() * sizeof(hf)) == 0;
                double mx = 0, dot = 0, na = 0, nb = 0;
                bool finite = true;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double a = float(ref[i]), b = float(got[i]);
                    if (!std::isfinite(a) || !std::isfinite(b)) { finite = false; continue; }
                    mx = std::max(mx, std::fabs(a - b)); dot += a * b; na += a * a; nb += b * b;
                }
                const double cosv = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : (same ? 1.0 : 0.0);
                const bool tol = finite && mx <= 1e-3 && cosv >= 0.99999;
                const char* par = same ? "0-ULP" : (tol ? "TOL" : "FAIL");
                if (!same && !tol) ++failures;
                Med mb, mv;
                const std::function<void()> fb = base;
                abba(q, fb, f, mb, mv);
                std::printf("ABBA %s M=%d tiles=%d le2=%d %-7s GU %.1f->%.1f us (%.0f->%.0f GB/s, %d->%d launches) "
                            "DN %.1f->%.1f us (%.0f->%.0f GB/s) E2E %.1f->%.1f us %.4fx (%.0f->%.0f GB/s) wall %.1f->%.1f "
                            "parity=%s maxabs=%.3g cos=%.7f\n",
                            name, m, shape.n_tiles, shape2.n_tiles_le2, v.n,
                            mb.gu, mv.gu, gu_mb * 1e-3 / (mb.gu * 1e-6), gu_mb * 1e-3 / (mv.gu * 1e-6), mb.ngu, mv.ngu,
                            mb.dn, mv.dn, dn_mb * 1e-3 / (mb.dn * 1e-6), dn_mb * 1e-3 / (mv.dn * 1e-6),
                            mb.e2e, mv.e2e, mb.e2e / mv.e2e,
                            (gu_mb + dn_mb) * 1e-3 / (mb.e2e * 1e-6), (gu_mb + dn_mb) * 1e-3 / (mv.e2e * 1e-6),
                            mb.wall, mv.wall, par, mx, cosv);
                rows.push_back({name, m, shape.n_tiles, v.n, mb, mv, gu_mb, dn_mb, par, mx, cosv});
            }
            ws.s32_bw = 0;
            ws.w20w_fast_pf = nt2_default;
        }
    }
};

void gpu() {
    auto env = [](const char* k) { return std::string(std::getenv(k) ? std::getenv(k) : ""); };
    check(env("ONEAPI_DEVICE_SELECTOR") == "level_zero:4", "requires physical Card 4 selector");
    check(b70_prof_enabled(), "B70_PROF queue profiling must be on");
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(devices.size() == 1, "exactly one visible GPU");
    sycl::device device = devices[0];
    const auto pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("Card 4 PCI %s %s\n", pci.c_str(), device.get_info<sycl::info::device::name>().c_str());
    check(pci == "0000:a3:00.0", "wrong PCI device (Card 4 = 0000:a3:00.0)");
    check(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (4ull << 30), "insufficient VRAM");
    const char* only = std::getenv("W25L_ONLY");
    auto run = [&]<uint32_t WT>() {
        if (only && std::string(only) != tname(WT)) { std::printf("SKIPPED %s (W25L_ONLY)\n", tname(WT)); return; }
        DeviceContext dev(device, 4);
        flush_buf = dev.alloc_dev<uint8_t>(kFlush);
        Fixture<WT>(dev).go();
    };
    run.template operator()<GGML_IQ2_XXS>();
    run.template operator()<GGML_IQ1_M>();
    run.template operator()<GGML_IQ1_S>();
    run.template operator()<GGML_IQ2_XS>();
    std::printf("\n%-8s %3s %5s %-7s | %-21s | %-21s | %-21s | %-21s | %-21s | %-21s | %7s %-6s %s\n",
                "fmt", "M", "tiles", "variant", "base GU us (GB/s)", "var GU us (GB/s)", "base DN us (GB/s)",
                "var DN us (GB/s)", "base E2E us (GB/s)", "var E2E us (GB/s)", "E2E x", "parity", "maxabs");
    auto c = [](double us, double mb) { static char b[8][32]; static int k = 0; k = (k + 1) & 7;
        std::snprintf(b[k], 32, "%8.1f (%4.0f)", us, mb * 1e-3 / (us * 1e-6)); return b[k]; };
    for (auto& r : rows)
        std::printf("%-8s %3d %5d %-7s | %-21s | %-21s | %-21s | %-21s | %-21s | %-21s | %7.4f %-6s %.3g\n",
                    r.fmt, r.m, r.tiles, r.var, c(r.b.gu, r.gu_mb), c(r.v.gu, r.gu_mb), c(r.b.dn, r.dn_mb),
                    c(r.v.dn, r.dn_mb), c(r.b.e2e, r.gu_mb + r.dn_mb), c(r.v.e2e, r.gu_mb + r.dn_mb),
                    r.b.e2e / r.v.e2e, r.parity, r.maxabs);
    std::printf("GPU checks=%d parity_failures=%d\n", checks, failures);
    check(failures == 0, "parity failure");
}
#endif
} // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef TEST_GPU_MODE
    setenv("B70_PROF", "1", 1);
    gpu();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
