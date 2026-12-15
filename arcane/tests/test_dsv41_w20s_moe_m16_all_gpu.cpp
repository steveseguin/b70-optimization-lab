// Wave-20S Track B. RC=16 + WG_N=16 + NT=2 for every DSV41 I-quant (B70_DSV41_MOE_M16_ALL).
// Operator gate only, with deterministic synthetic XMX banks.
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>

namespace {
using namespace b70;
namespace dp = b70::dsv41_moe_dpas;
namespace d = dp::detail;
using Hit = dsv41_ep::EpRankHit;
using hf = sycl::half;
constexpr int experts = 64;
int checks = 0;

void check(bool ok, const char* message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}

constexpr uint32_t kTypes[] = {GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S,
                               GGML_IQ3_XXS, GGML_IQ3_S};

// 512 hits over 64 experts (W20R M=512 histogram). Tokens wrap at M, so
// M < 86 is a grid-sizing stress case rather than a real EP6 router output.
std::vector<Hit> routes(int m) {
    std::vector<int> counts;
    for (int i = 0; i < 4; ++i)
        counts.insert(counts.end(), {1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9, 10, 12, 15, 16, 18});
    std::vector<Hit> hits;
    for (int e = 0; e < int(counts.size()); ++e)
        for (int i = 0; i < counts[e]; ++i) {
            int j = int(hits.size());
            hits.push_back({j % m, j / m % dsv41_ep::kTopK, (e * 37) % experts, 0.125f + 0.015625f * (j % 6)});
        }
    check(hits.size() == 512, "route shape");
    return hits;
}

template<uint32_t WT>
void slm_sizes() {
    constexpr bool packed = dp::is_iq1(WT);
    using G = d::EsimdDsv41GateUpDpasKernel<WT, false, 16, true, packed, 16>;
    using D = d::EsimdDsv41DownScaleDpasKernel<WT, 16, true, packed, 2, true, 16>;
    constexpr uint32_t lut = packed ? 4096u : uint32_t(d::lut_dw_for<WT>()) * 4u;
    static_assert(G::SLM_TOTAL_BYTES == lut + 8192u && D::SLM_TOTAL_BYTES == G::SLM_TOTAL_BYTES);
    static_assert(G::SLM_TOTAL_BYTES <= 32768u);
    std::printf("SLM %u RC16 WG_N16 NT2 = %u B\n", WT, G::SLM_TOTAL_BYTES);
}

void cpu() {
    slm_sizes<GGML_IQ1_S>(); slm_sizes<GGML_IQ1_M>(); slm_sizes<GGML_IQ2_XXS>(); slm_sizes<GGML_IQ2_XS>();
    slm_sizes<GGML_IQ2_S>(); slm_sizes<GGML_IQ3_XXS>(); slm_sizes<GGML_IQ3_S>();
    static_assert(d::EsimdDsv41GateUpDpasKernel<GGML_IQ2_S, false, 16, true, false, 16>::SLM_TOTAL_BYTES == 24576);
    static_assert(d::EsimdDsv41GateUpDpasKernel<GGML_IQ2_XS, false, 16, true, false, 16>::SLM_TOTAL_BYTES == 16384);
    unsetenv("B70_DSV41_MOE_M16_ALL");
    check(dp::moe_dpas_m16_all_enabled(), "default m16_all on");
    { dp::Dsv41MoeDpasWorkspace ws; check(ws.m16_all, "workspace default m16_all"); }
    setenv("B70_DSV41_MOE_M16_ALL", "0", 1);
    { dp::Dsv41MoeDpasWorkspace ws; check(!ws.m16_all, "workspace kill switch"); }
    check(!dp::supports_m16(GGML_IQ2_XXS, GGML_IQ2_XXS, true), "3-arg follows env kill switch");
    unsetenv("B70_DSV41_MOE_M16_ALL");
    check(dp::supports_m16(GGML_IQ2_XXS, GGML_IQ2_XXS, true), "3-arg follows env default");
    // Kill-switch contract: exactly the Wave-20R predicate.
    const uint32_t all[] = {GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S,
                            GGML_IQ3_XXS, GGML_IQ3_S, GGML_Q2_K};
    for (uint32_t gu : all)
        for (uint32_t dn : all)
            for (bool slm : {false, true}) {
                const bool w20r = slm && dp::is_iq1(gu) && (dp::is_iq1(dn) || !dp::is_dsv41_dpas_type(dn));
                check(dp::supports_m16(gu, dn, slm, false) == w20r, "kill switch predicate");
                const bool all_on = slm && dp::is_dsv41_dpas_type(gu);
                check(dp::supports_m16(gu, dn, slm, true) == all_on, "m16_all predicate");
            }
    PageAlignedBuffer<uint8_t> stage;
    for (int m : {16, 64, 256, 512}) {
        auto hits = routes(m);
        auto p = dp::pack_dsv41_moe_meta(hits.data(), 512, m, experts, stage, true);
        check(p.stride() == 16 && p.n_tiles_9to16 == 24, "hybrid plan");
        auto b = dp::pack_dsv41_moe_meta(hits.data(), 512, m, experts, stage, false);
        check(b.stride() == 8 && !b.n_tiles_9to16, "base plan");
    }
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
constexpr int E = 5120, FF = 2304;
int exact = 0;

template<class T>
void same(const std::vector<T>& ref, const std::vector<T>& got, const char* what) {
    check(ref.size() == got.size(), "size");
    bool finite = true;
    for (size_t i = 0; i < ref.size() && finite; i += 97) finite = std::isfinite(float(ref[i]));
    check(finite, "nonfinite reference");
    if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(T))) {
        std::fprintf(stderr, "0-ULP mismatch: %s\n", what);
        check(false, "0-ULP parity");
    }
    ++exact;
}

const char* tname(uint32_t t) {
    switch (t) {
    case GGML_IQ1_S: return "IQ1_S"; case GGML_IQ1_M: return "IQ1_M"; case GGML_IQ2_XXS: return "IQ2_XXS";
    case GGML_IQ2_XS: return "IQ2_XS"; case GGML_IQ2_S: return "IQ2_S"; case GGML_IQ3_XXS: return "IQ3_XXS";
    default: return "IQ3_S";
    }
}

template<class A, class B>
double abba(sycl::queue& q, const char* type, const char* op, int m, A a, B b) {
    for (int i = 0; i < 2; ++i) { a(); b(); }
    q.wait_and_throw();
    auto time = [&](auto& run) {
        const auto start = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    };
    std::array<double, 16> x, y;
    for (int i = 0; i < 16; i += 2) {
        x[i] = time(a);
        y[i] = time(b);
        y[i + 1] = time(b);
        x[i + 1] = time(a);
    }
    auto median = [](auto& v) { std::sort(v.begin(), v.end()); return (v[7] + v[8]) / 2; };
    double ua = median(x), ub = median(y);
    std::printf("ABBA %s %s M=%d %.3f -> %.3f us %.5fx %s\n", type, op, m, ua, ub, ua / ub,
                ua >= 1.02 * ub ? "win" : (ub >= 1.02 * ua ? "loss" : "flat"));
    return ua / ub;
}

template<uint32_t WT>
struct Fixture {
    static constexpr bool iq1 = dp::is_iq1(WT);
    static constexpr size_t dw = size_t(E / 256) * FF * d::block_bytes(WT) / 4;
    DeviceContext& dev;
    sycl::queue& q;
    dp::Dsv41MoeDpasWorkspace ws;
    PageAlignedBuffer<uint8_t> stage;
    dp::Dsv41MoEDpasPreparedPlan p;
    uint32_t *gate, *up, *down;
    float *y, *fb;
    hf* yh;
    const char* name = tname(WT);

    explicit Fixture(DeviceContext& device) : dev(device), q(dev.q) {
        ws.allocate(&dev, 512, 512, E, FF);
        y = dev.alloc_dev<float>(512 * E);
        yh = dev.alloc_dev<hf>(512 * E);
        fb = dev.alloc_dev<float>(512 * FF);
        std::mt19937 rng(140 + WT);
        std::vector<hf> x(512 * E);
        for (auto& a : x) a = hf(std::uniform_real_distribution<float>(-0.25f, 0.25f)(rng));
        q.memcpy(ws.d_x_hf, x.data(), x.size() * sizeof(hf)).wait_and_throw();
        // Generate directly in the repacked layout. Pin the FP16 scale exponents only.
        std::vector<uint32_t> bank(dw * experts);
        auto weights = [&] {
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
                    else if constexpr (WT == GGML_IQ2_XS) off_hw = iq12_moe_dpas::kIq2xsOffDHw;
                    else if constexpr (WT == GGML_IQ2_S) off_hw = iq12_moe_dpas::kIq2sOffDHw;
                    else if constexpr (WT == GGML_IQ3_XXS) off_hw = iq3_moe_dpas::kIq3xxsOffDHw;
                    else off_hw = iq3_moe_dpas::kIq3sOffDHw;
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
        gate = weights(); up = weights(); down = weights();
    }

    void plan(int m, bool allow) {
        auto hits = routes(m);
        p = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), 512, m, experts, ws, stage, false, allow);
    }

    template<class T>
    std::vector<T> read(const T* src, int width) {
        std::vector<T> v(size_t(p.n_hits) * width);
        q.memcpy(v.data(), src, v.size() * sizeof(T)).wait_and_throw();
        return v;
    }

    static const uint8_t* bytes(const void* v) { return reinterpret_cast<const uint8_t*>(v); }

    // mode 0: FP32 down, 1: FP16 down, 2: GateUp FP32 fallback (Q2_K down).
    void launch(int mode, bool rc4) {
        const bool run_dn = mode != 2;
        check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up),
            run_dn ? WT : uint32_t(GGML_Q2_K), run_dn ? bytes(down) : nullptr, nullptr,
            mode == 0 ? y : nullptr, mode == 2 ? fb : nullptr, p, experts, FF, E, 10.0f,
            ws, ws.d_x_hf, true, rc4, mode == 1 ? yh : nullptr) == run_dn, "production launch");
    }

    struct Out { std::vector<hf> act; std::vector<float> y32; std::vector<hf> y16; std::vector<float> fb; };

    Out run(int m, bool allow, bool m16_all, bool rc4) {
        ws.m16_all = m16_all;
        ws.wgn16 = true;
        plan(m, allow);
        Out o;
        for (int mode = 0; mode < 3; ++mode) {
            q.memset(ws.d_act_hf, 0xff, 512 * FF * sizeof(hf));
            q.memset(y, 0xff, 512 * E * sizeof(float));
            q.memset(yh, 0xff, 512 * E * sizeof(hf));
            q.memset(fb, 0xff, 512 * FF * sizeof(float));
            launch(mode, rc4);
            if (mode == 0) { o.act = read(ws.d_act_hf, FF); o.y32 = read(y, E); }
            if (mode == 1) o.y16 = read(yh, E);
            if (mode == 2) o.fb = read(fb, FF);
        }
        return o;
    }

    void parity(int m) {
        // Reference: no 9..16 bucket, no RC4 bucket -> RC=8, WG_N=8, NT=1 throughout.
        Out ref = run(m, false, true, false);
        check(p.stride() == 8 && !p.n_tiles_9to16, "reference plan");
        Out got = run(m, dp::supports_m16(WT, WT, true, true), true, true);
        check(p.stride() == 16 && p.n_tiles_9to16 == 24, "m16_all hybrid plan");
        same(ref.act, got.act, "GateUp FP16 act"); same(ref.y32, got.y32, "Down FP32");
        same(ref.y16, got.y16, "Down FP16"); same(ref.fb, got.fb, "GateUp FP32 fallback");
        // Kill switch: Wave-20R predicate and dispatch.
        const bool w20r = dp::supports_m16(WT, WT, true, false);
        check(w20r == iq1, "kill-switch predicate");
        Out off = run(m, w20r, false, true);
        check((p.stride() == 16) == iq1, "kill-switch plan");
        same(ref.y32, off.y32, "kill-switch FP32"); same(ref.y16, off.y16, "kill-switch FP16");
        if constexpr (!iq1) {
            // Convenience wrapper must also honor ws.m16_all=false even when the env var is unset.
            auto hits = routes(m);
            ws.m16_all = false;
            q.memset(yh, 0xff, 512 * E * sizeof(hf));
            check(dp::launch_dsv41_routed_moe_dpas(
                      q, WT, bytes(gate), bytes(up), WT, bytes(down), nullptr, nullptr, nullptr,
                      hits.data(), int(hits.size()), m, experts, FF, E, 10.0f, ws, stage,
                      ws.d_x_hf, true, true, yh),
                  "wrapper honors ws.m16_all=false");
            same(ref.y16, read(yh, E), "wrapper m16_all=false FP16");
            // A hybrid plan launched with m16_all off is rejected, never silently run.
            ws.m16_all = true;
            plan(m, true);
            ws.m16_all = false;
            bool threw = false;
            try { launch(0, true); } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "kill switch rejects hybrid plan");
            ws.m16_all = true;
        }
        std::printf("PARITY %s M=%d 0-ULP act/FP32/FP16/fallback + kill-switch OK\n", name, m);
    }

    template<int R, int WN>
    void gu(int off, int count) {
        constexpr bool packed = iq1;
        using K = d::EsimdDsv41GateUpDpasKernel<WT, false, R, true, packed, WN>;
        const auto lut = packed ? ws.d_packed2b : ws.lut_for<WT>();
        auto o = d::compute_meta_offsets(p.n_tiles, p.stride());
        auto ints = [&](size_t x) { return reinterpret_cast<const int32_t*>(ws.d_meta + x); };
        q.parallel_for(sycl::nd_range<2>({size_t(count), size_t(FF / 16 + WN - 1) / WN * WN}, {1, size_t(WN)}),
            K{gate, up, ws.d_x_hf, lut, ints(o.exp), ints(o.cnt), ints(o.tok), ints(o.slot), p.gu_inl,
              ws.d_act_hf, nullptr, dw, FF, E, 10.0f, off, p.stride()});
    }

    template<int R, int WN, int NT>
    void dn(int off, int count) {
        constexpr bool packed = iq1;
        using K = d::EsimdDsv41DownScaleDpasKernel<WT, R, true, packed, NT, true, WN>;
        const auto lut = packed ? ws.d_packed2b : ws.lut_for<WT>();
        auto o = d::compute_meta_offsets(p.n_tiles, p.stride());
        auto ints = [&](size_t x) { return reinterpret_cast<const int32_t*>(ws.d_meta + x); };
        q.parallel_for(sycl::nd_range<2>({size_t(count), size_t(E / 16 / NT + WN - 1) / WN * WN}, {1, size_t(WN)}),
            K{down, ws.d_act_hf, lut, ints(o.exp), ints(o.cnt), ints(o.slot),
              reinterpret_cast<const float*>(ws.d_meta + o.wt), p.dn_inl, nullptr,
              dw, E, FF, off, p.stride(), yh});
    }

    void bench(int m) {
        // End to end, FP16 down (production EP6 path): Wave-20R dispatch vs m16_all.
        auto base = [&] { ws.m16_all = false; plan(m, dp::supports_m16(WT, WT, true, false)); };
        auto full = [&] { ws.m16_all = true; plan(m, true); };
        // Plans are re-prepared inside each arm (metadata upload is part of both).
        abba(q, name, "E2E_m16_all", m,
             [&] { base(); launch(1, true); }, [&] { full(); launch(1, true); });
        // Isolated variants on the hybrid plan's buckets.
        full();
        const int end8 = p.n_tiles - p.n_tiles_9to16, le4 = p.n_tiles_le4;
        abba(q, name, "GU16_WN8->WN16", m, [&] { gu<16, 8>(end8, p.n_tiles_9to16); },
                                            [&] { gu<16, 16>(end8, p.n_tiles_9to16); });
        abba(q, name, "DN16_WN8NT1->WN8NT2", m, [&] { dn<16, 8, 1>(end8, p.n_tiles_9to16); },
                                                 [&] { dn<16, 8, 2>(end8, p.n_tiles_9to16); });
        abba(q, name, "DN16_WN8NT1->WN16NT2", m, [&] { dn<16, 8, 1>(end8, p.n_tiles_9to16); },
                                                  [&] { dn<16, 16, 2>(end8, p.n_tiles_9to16); });
        abba(q, name, "DN16_WN8NT2->WN16NT2", m, [&] { dn<16, 8, 2>(end8, p.n_tiles_9to16); },
                                                  [&] { dn<16, 16, 2>(end8, p.n_tiles_9to16); });
        abba(q, name, "DN8_NT1->NT2", m, [&] { dn<8, 8, 1>(le4, end8 - le4); },
                                          [&] { dn<8, 8, 2>(le4, end8 - le4); });
        abba(q, name, "DN4_NT1->NT2", m, [&] { dn<4, 8, 1>(0, le4); }, [&] { dn<4, 8, 2>(0, le4); });
        // Hybrid vs non-hybrid plan, both under m16_all (does the RC16 bucket pay by itself?).
        abba(q, name, "E2E_rc8plan->m16plan", m,
             [&] { ws.m16_all = true; plan(m, false); launch(1, true); },
             [&] { full(); launch(1, true); });
    }

    void isolated_parity() {
        // Direct-kernel 0-ULP check of every variant timed in bench(), M=512 plan.
        ws.m16_all = true;
        plan(512, true);
        const int end8 = p.n_tiles - p.n_tiles_9to16, le4 = p.n_tiles_le4, big = p.n_tiles_9to16;
        q.memset(ws.d_act_hf, 0, 512 * FF * sizeof(hf));
        gu<4, 8>(0, le4); gu<8, 8>(le4, end8 - le4); gu<16, 8>(end8, big);
        auto act_ref = read(ws.d_act_hf, FF);
        gu<16, 16>(end8, big);
        same(act_ref, read(ws.d_act_hf, FF), "GU16 WN16");
        auto down_all = [&]<int NT, int WN16>() {
            q.memset(yh, 0, 512 * E * sizeof(hf));
            dn<4, 8, NT>(0, le4); dn<8, 8, NT>(le4, end8 - le4); dn<16, WN16, NT>(end8, big);
            return read(yh, E);
        };
        auto ref = down_all.template operator()<1, 8>();
        same(ref, down_all.template operator()<2, 8>(), "DN NT2 WN8");
        same(ref, down_all.template operator()<2, 16>(), "DN NT2 WN16");
        same(ref, down_all.template operator()<1, 16>(), "DN NT1 WN16");
    }

    void go() {
        for (int m : {16, 64, 256, 512}) parity(m);
        isolated_parity();
        for (int m : {256, 512}) bench(m);
    }
};

void gpu() {
    auto env = [](const char* k) { return std::string(std::getenv(k) ? std::getenv(k) : ""); };
    check(env("ZE_AFFINITY_MASK") == "4" && env("ONEAPI_DEVICE_SELECTOR") == "level_zero:0",
          "requires masked physical Card 4");
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(devices.size() == 1, "expected exactly one masked GPU");
    const auto& device = devices.front();
    check(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
          device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:a3:00.0" &&
          device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "wrong PCI device");
    check(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (4ull << 30), "insufficient VRAM");
    std::puts("Card 4 PCI 0000:a3:00.0");
    const char* only = std::getenv("W20S_ONLY");
    auto run = [&]<uint32_t WT>() {
        if (only && std::string(only) != tname(WT)) { std::printf("SKIPPED %s (W20S_ONLY)\n", tname(WT)); return; }
        DeviceContext dev(device, 4);
        Fixture<WT>(dev).go();
    };
    run.template operator()<GGML_IQ1_S>();
    run.template operator()<GGML_IQ1_M>();
    run.template operator()<GGML_IQ2_XXS>();
    run.template operator()<GGML_IQ2_XS>();
    run.template operator()<GGML_IQ2_S>();
    run.template operator()<GGML_IQ3_XXS>();
    run.template operator()<GGML_IQ3_S>();
    std::printf("GPU checks=%d failures=0 exact=%d memcmp=0\n", checks, exact);
}
#endif
} // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef TEST_GPU_MODE
    gpu();
#else
    cpu();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
