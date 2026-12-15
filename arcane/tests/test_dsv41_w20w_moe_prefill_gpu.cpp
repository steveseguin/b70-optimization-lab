// Wave-20W Track A. Dsv41MoeDpasWorkspace::w20w_fast_pf: SLM-A DownScale NT=2 on
// non-hybrid plans (RC4/RC8). Operator gate only, deterministic synthetic XMX banks
// (512 hits over 64 experts). Candidates WG_N=16 at RC=8 and a double-buffered SLM A
// tile were 0-ULP but lost and were reverted (notes in the Wave-20W Track A report).
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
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

// Same histogram as Wave-20S: 512 hits over 64 experts.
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

void cpu() {
    // NT=2 does not change the SLM layout.
    static_assert(d::EsimdDsv41DownScaleDpasKernel<GGML_IQ2_S, 8, true, false, 2, true>::SLM_TOTAL_BYTES ==
                  d::EsimdDsv41DownScaleDpasKernel<GGML_IQ2_S, 8, true, false, 1, true>::SLM_TOTAL_BYTES);
    static_assert(d::EsimdDsv41DownScaleDpasKernel<GGML_IQ1_M, 8, true, true, 2, true>::SLM_TOTAL_BYTES == 4096u + 4096u);
    { dp::Dsv41MoeDpasWorkspace ws; check(ws.w20w_fast_pf, "workspace default w20w_fast_pf"); }
    PageAlignedBuffer<uint8_t> stage;
    for (int m : {16, 128, 256, 512}) {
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
uint8_t* flush_buf = nullptr;
constexpr size_t kFlush = 256ull << 20;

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

// ABBA, 16 samples per arm, a 256 MiB L2-busting memset before every timed sample.
template<class A, class B>
double abba(sycl::queue& q, const char* type, const char* op, int m, A a, B b) {
    for (int i = 0; i < 2; ++i) { a(); b(); }
    q.wait_and_throw();
    auto time = [&](auto& run) {
        q.memset(flush_buf, 0x5a, kFlush).wait_and_throw();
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
                ua >= 1.05 * ub ? "GO" : (ub >= 1.02 * ua ? "loss" : "below-gate"));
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
        std::mt19937 rng(145 + WT);
        std::vector<hf> x(512 * E);
        for (auto& a : x) a = hf(std::uniform_real_distribution<float>(-0.25f, 0.25f)(rng));
        q.memcpy(ws.d_x_hf, x.data(), x.size() * sizeof(hf)).wait_and_throw();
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
    void launch(int mode) {
        const bool run_dn = mode != 2;
        check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up),
            run_dn ? WT : uint32_t(GGML_Q2_K), run_dn ? bytes(down) : nullptr, nullptr,
            mode == 0 ? y : nullptr, mode == 2 ? fb : nullptr, p, experts, FF, E, 10.0f,
            ws, ws.d_x_hf, true, true, mode == 1 ? yh : nullptr) == run_dn, "production launch");
    }

    struct Out { std::vector<hf> act; std::vector<float> y32; std::vector<hf> y16; std::vector<float> fb; };

    Out run(int m, bool hybrid, bool fast) {
        ws.w20w_fast_pf = fast;
        plan(m, hybrid);
        check(bool(p.n_tiles_9to16) == hybrid, "plan shape");
        Out o;
        for (int mode = 0; mode < 3; ++mode) {
            q.memset(ws.d_act_hf, 0xff, 512 * FF * sizeof(hf));
            q.memset(y, 0xff, 512 * E * sizeof(float));
            q.memset(yh, 0xff, 512 * E * sizeof(hf));
            q.memset(fb, 0xff, 512 * FF * sizeof(float));
            launch(mode);
            if (mode == 0) { o.act = read(ws.d_act_hf, FF); o.y32 = read(y, E); }
            if (mode == 1) o.y16 = read(yh, E);
            if (mode == 2) o.fb = read(fb, FF);
        }
        return o;
    }

    void parity(int m, bool hybrid) {
        Out ref = run(m, hybrid, false);
        Out got = run(m, hybrid, true);
        same(ref.act, got.act, "GateUp FP16 act"); same(ref.y32, got.y32, "Down FP32");
        same(ref.y16, got.y16, "Down FP16"); same(ref.fb, got.fb, "GateUp FP32 fallback");
        std::printf("PARITY %s M=%d %s fast_pf false==true 0-ULP act/FP32/FP16/fallback\n",
                    name, m, hybrid ? "hybrid" : "rc8plan");
    }

    template<int R, int NT>
    void dn(int off, int count) {
        constexpr int WN = 8;
        using K = d::EsimdDsv41DownScaleDpasKernel<WT, R, true, iq1, NT, true, WN>;
        const auto lut = iq1 ? ws.d_packed2b : ws.lut_for<WT>();
        auto o = d::compute_meta_offsets(p.n_tiles, p.stride());
        auto ints = [&](size_t x) { return reinterpret_cast<const int32_t*>(ws.d_meta + x); };
        q.parallel_for(sycl::nd_range<2>({size_t(count), size_t(E / 16 / NT + WN - 1) / WN * WN}, {1, size_t(WN)}),
            K{down, ws.d_act_hf, lut, ints(o.exp), ints(o.cnt), ints(o.slot),
              reinterpret_cast<const float*>(ws.d_meta + o.wt), p.dn_inl, nullptr,
              dw, E, FF, off, p.stride(), yh});
    }

    void bench(int m) {
        // The hybrid plan's dispatch is unchanged by w20w_fast_pf (expect ~1.00x).
        for (bool hybrid : {true, false, false}) {
            const char* tag = hybrid ? "E2E_hybrid_fast_pf" : "E2E_rc8plan_fast_pf";
            abba(q, name, tag, m,
                 [&] { ws.w20w_fast_pf = false; plan(m, hybrid); launch(1); },
                 [&] { ws.w20w_fast_pf = true; plan(m, hybrid); launch(1); });
        }
        // Isolated DownScale on the non-hybrid plan: NT=1 (Wave-20V) vs NT=2.
        plan(m, false);
        const int le4 = p.n_tiles_le4, n8 = p.n_tiles - le4;
        abba(q, name, "DN8_rc8plan_NT1->NT2", m, [&] { dn<8, 1>(le4, n8); }, [&] { dn<8, 2>(le4, n8); });
        abba(q, name, "DN4_rc8plan_NT1->NT2", m, [&] { dn<4, 1>(0, le4); }, [&] { dn<4, 2>(0, le4); });
        abba(q, name, "DN_rc8plan_NT1->NT2", m, [&] { dn<4, 1>(0, le4); dn<8, 1>(le4, n8); },
                                                 [&] { dn<4, 2>(0, le4); dn<8, 2>(le4, n8); });
    }

    void go(bool timed) {
        for (int m : {16, 128, 256, 512})
            for (bool hybrid : {true, false}) parity(m, hybrid);
        if (timed) for (int m : {256, 512}) bench(m);
        else std::printf("SKIPPED %s bench (gate formats are IQ1_M, IQ2_XXS, IQ2_XS)\n", name);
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
    const char* only = std::getenv("W20W_ONLY");
    auto run = [&]<uint32_t WT>(bool timed) {
        if (only && std::string(only) != tname(WT)) { std::printf("SKIPPED %s (W20W_ONLY)\n", tname(WT)); return; }
        DeviceContext dev(device, 4);
        flush_buf = dev.alloc_dev<uint8_t>(kFlush);
        Fixture<WT>(dev).go(timed);
    };
    run.template operator()<GGML_IQ1_M>(true);
    run.template operator()<GGML_IQ2_XXS>(true);
    run.template operator()<GGML_IQ2_XS>(true);
    run.template operator()<GGML_IQ1_S>(false);
    run.template operator()<GGML_IQ2_S>(false);
    run.template operator()<GGML_IQ3_XXS>(false);
    run.template operator()<GGML_IQ3_S>(false);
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
