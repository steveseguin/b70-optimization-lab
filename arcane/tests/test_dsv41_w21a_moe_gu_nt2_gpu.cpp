// Wave-21A Track B. GateUp N_TILES=2 standalone Card-5 operator gate.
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

constexpr uint32_t kTypes[] = {GGML_IQ1_M, GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS,
                               GGML_IQ2_S, GGML_IQ3_S, GGML_IQ3_XXS};

std::vector<Hit> routes(int m, int n_hits) {
    check(n_hits == 256 || n_hits == 512, "route count");
    std::vector<int> counts;
    for (int i = 0; i < 4; ++i) {
        if (n_hits == 512)
            counts.insert(counts.end(), {1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9, 10, 12, 15, 16, 18});
        else
            counts.insert(counts.end(), {2, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 6, 7, 8, 10});
    }
    std::vector<Hit> hits;
    for (int e = 0; e < int(counts.size()); ++e)
        for (int i = 0; i < counts[e]; ++i) {
            int j = int(hits.size());
            hits.push_back({j % m, j / m % dsv41_ep::kTopK, (e * 37) % experts,
                            0.125f + 0.015625f * (j % 6)});
        }
    check(int(hits.size()) == n_hits, "route shape");
    return hits;
}

void cpu() {
    using G1 = d::EsimdDsv41GateUpDpasKernel<GGML_IQ2_S, false, 8, true, false, 8, 1, 1>;
    using G2 = d::EsimdDsv41GateUpDpasKernel<GGML_IQ2_S, false, 8, true, false, 8, 1, 2>;
    static_assert(G1::SLM_TOTAL_BYTES == G2::SLM_TOTAL_BYTES);
    static_assert(d::EsimdDsv41GateUpDpasKernel<GGML_IQ1_M, true, 4, true, true, 8, 1, 2>::SLM_TOTAL_BYTES == 6144u);
    unsetenv("B70_DSV41_W21A_GU_NT2");
    { dp::Dsv41MoeDpasWorkspace ws; check(!ws.w21a_gu_nt2, "workspace default opt-in off w21a_gu_nt2"); }
    setenv("B70_DSV41_W21A_GU_NT2", "1", 1);
    { dp::Dsv41MoeDpasWorkspace ws; check(ws.w21a_gu_nt2, "workspace opt-in on w21a_gu_nt2"); }
    setenv("B70_DSV41_W21A_GU_NT2", "0", 1);
    { dp::Dsv41MoeDpasWorkspace ws; check(!ws.w21a_gu_nt2, "workspace kill switch"); }
    unsetenv("B70_DSV41_W21A_GU_NT2");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
constexpr int E = 5120, FF = 2304, FF_TAIL = 240;
int exact = 0;
uint8_t* flush_buf = nullptr;
constexpr size_t kFlush = 256ull << 20;

template<class T>
void same(const std::vector<T>& ref, const std::vector<T>& got, const char* what) {
    check(ref.size() == got.size(), "size");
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
                ua >= 1.04 * ub ? "GO" : (ub >= 1.02 * ua ? "loss" : "below-gate"));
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
    float *fb, *small_fb;
    hf *yh, *small_act;
    const char* name = tname(WT);
    double gu_ratio[2][2]{};
    double e2e_ratio[2]{};

    explicit Fixture(DeviceContext& device) : dev(device), q(dev.q) {
        ws.allocate(&dev, 512, 512, E, FF);
        yh = dev.alloc_dev<hf>(512 * E);
        fb = dev.alloc_dev<float>(512 * FF);
        small_act = dev.alloc_dev<hf>(512 * FF_TAIL);
        small_fb = dev.alloc_dev<float>(512 * FF_TAIL);
        std::mt19937 rng(149 + WT);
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

    void plan(int m, int n_hits) {
        auto hits = routes(m, n_hits);
        p = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), n_hits, m, experts, ws, stage, false, false);
        check(p.stride() == 8 && !p.n_tiles_9to16 && !p.use_inline, "non-hybrid plan");
    }

    template<class T>
    std::vector<T> read(const T* src, int n_hits, int width) {
        std::vector<T> v(size_t(n_hits) * width);
        q.memcpy(v.data(), src, v.size() * sizeof(T)).wait_and_throw();
        return v;
    }

    static const uint8_t* bytes(const void* v) { return reinterpret_cast<const uint8_t*>(v); }

    void launch(bool nt2, bool e2e) {
        ws.w21a_gu_nt2 = nt2;
        check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up),
            e2e ? WT : uint32_t(GGML_Q2_K), e2e ? bytes(down) : nullptr, nullptr, nullptr,
            e2e ? nullptr : fb, p, experts, FF, E, 10.0f, ws, ws.d_x_hf, true, true,
            e2e ? yh : nullptr) == e2e, "production launch");
    }

    void production_parity() {
        plan(512, 512);
        {
            auto run_e2e = [&](bool nt2) {
                q.memset(ws.d_act_hf, 0xff, 512 * FF * sizeof(hf));
                q.memset(yh, 0xff, 512 * E * sizeof(hf));
                launch(nt2, true);
                return read(yh, 512, E);
            };
            same(run_e2e(false), run_e2e(true), "production GateUp+DownScale");
            auto run_fallback = [&](bool nt2) {
                q.memset(fb, 0xff, 512 * FF * sizeof(float));
                launch(nt2, false);
                return read(fb, 512, FF);
            };
            same(run_fallback(false), run_fallback(true), "production fallback_act_f32");
            std::printf("PARITY %s production fallback_act_f32 0-ULP poison=0xff\n", name);
        }
        auto act_ref = [&] {
            q.memset(ws.d_act_hf, 0xff, 512 * FF * sizeof(hf));
            launch(false, true);
            return read(ws.d_act_hf, 512, FF);
        }();
        q.memset(ws.d_act_hf, 0xff, 512 * FF * sizeof(hf));
        launch(true, true);
        same(act_ref, read(ws.d_act_hf, 512, FF), "production act_hf");
        std::printf("PARITY %s production act_hf + E2E 0-ULP poison=0xff\n", name);
    }

    template<int R, int NT, bool OUT32>
    void gu(int ff, int off, int count) {
        using K = d::EsimdDsv41GateUpDpasKernel<WT, OUT32, R, true, iq1, 8, 1, NT>;
        const auto lut = iq1 ? ws.d_packed2b : ws.lut_for<WT>();
        auto o = d::compute_meta_offsets(p.n_tiles, p.stride());
        auto ints = [&](size_t x) { return reinterpret_cast<const int32_t*>(ws.d_meta + x); };
        const size_t tiles = (size_t(ff / 16) + NT - 1) / NT;
        const size_t groups = (tiles + 7) / 8;
        q.parallel_for(sycl::nd_range<2>({size_t(count), groups * 8}, {1, size_t(8)}),
            K{gate, up, ws.d_x_hf, lut, ints(o.exp), ints(o.cnt), ints(o.tok), ints(o.slot), p.gu_inl,
              OUT32 ? nullptr : (ff == FF ? ws.d_act_hf : small_act),
              OUT32 ? (ff == FF ? fb : small_fb) : nullptr,
              dw, ff, E, 10.0f, off, p.stride()});
    }

    template<int R, bool OUT32>
    void direct_parity(int ff) {
        const int off = R == 4 ? 0 : p.n_tiles_le4;
        const int count = R == 4 ? p.n_tiles_le4 : p.n_tiles - p.n_tiles_le4;
        auto run = [&](auto nt) {
            constexpr int NT = decltype(nt)::value;
            if constexpr (OUT32) q.memset(ff == FF ? fb : small_fb, 0xff, size_t(512) * ff * sizeof(float));
            else q.memset(ff == FF ? ws.d_act_hf : small_act, 0xff, size_t(512) * ff * sizeof(hf));
            gu<R, NT, OUT32>(ff, off, count);
            if constexpr (OUT32) return read(ff == FF ? fb : small_fb, 512, ff);
            else return read(ff == FF ? ws.d_act_hf : small_act, 512, ff);
        };
        auto ref = run(std::integral_constant<int, 1>{});
        auto got = run(std::integral_constant<int, 2>{});
        same(ref, got, OUT32 ? "direct fallback_act_f32" : "direct act_hf");
        std::printf("PARITY %s RC=%d FF=%d %s NT1==NT2 0-ULP poison=0xff\n",
                    name, R, ff, OUT32 ? "fallback_act_f32" : "act_hf");
    }

    void direct_parity_all() {
        plan(512, 512);
        for (int ff : {FF, FF_TAIL}) {
            direct_parity<4, false>(ff); direct_parity<4, true>(ff);
            direct_parity<8, false>(ff); direct_parity<8, true>(ff);
        }
    }

    void bench() {
        for (int mi = 0; mi < 2; ++mi) {
            const int m = mi == 0 ? 256 : 512;
            const int nh = m;
            plan(m, nh);
            gu_ratio[0][mi] = abba(q, name, "GU4_NT1->NT2", m,
                [&] { gu<4, 1, false>(FF, 0, p.n_tiles_le4); },
                [&] { gu<4, 2, false>(FF, 0, p.n_tiles_le4); });
            gu_ratio[1][mi] = abba(q, name, "GU8_NT1->NT2", m,
                [&] { gu<8, 1, false>(FF, p.n_tiles_le4, p.n_tiles - p.n_tiles_le4); },
                [&] { gu<8, 2, false>(FF, p.n_tiles_le4, p.n_tiles - p.n_tiles_le4); });
            e2e_ratio[mi] = abba(q, name, "E2E_GU_DN_NT1->NT2", m,
                [&] { launch(false, true); }, [&] { launch(true, true); });
        }
        for (int r = 0; r < 2; ++r) {
            const bool go = gu_ratio[r][0] >= 1.04 && gu_ratio[r][1] >= 1.04 &&
                            e2e_ratio[0] >= 1.0 && e2e_ratio[1] >= 1.0;
            std::printf("PROMOTION_CANDIDATE %s RC=%d %s GU256=%.5fx GU512=%.5fx E2E256=%.5fx E2E512=%.5fx\n",
                        name, r == 0 ? 4 : 8, go ? "YES" : "NO", gu_ratio[r][0], gu_ratio[r][1],
                        e2e_ratio[0], e2e_ratio[1]);
        }
    }

    void go() {
        production_parity();
        direct_parity_all();
        bench();
    }
};

void gpu() {
    auto env = [](const char* k) { return std::string(std::getenv(k) ? std::getenv(k) : ""); };
    check(env("ONEAPI_DEVICE_SELECTOR") == "level_zero:5", "requires physical Card 5 selector");
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::device device;
    bool found = false;
    for (const auto& candidate : devices) {
        if (candidate.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            candidate.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0") {
            device = candidate;
            found = true;
            break;
        }
    }
    check(found && device.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
          "wrong PCI device");
    check(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (4ull << 30), "insufficient VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0 ONEAPI_DEVICE_SELECTOR=level_zero:5");
    const char* only = std::getenv("W21A_ONLY");
    auto run = [&]<uint32_t WT>() {
        if (only && std::string(only) != tname(WT)) {
            std::printf("SKIPPED %s (W21A_ONLY)\n", tname(WT));
            return;
        }
        DeviceContext dev(device, 5);
        flush_buf = dev.alloc_dev<uint8_t>(kFlush);
        Fixture<WT>(dev).go();
    };
    run.template operator()<GGML_IQ1_M>();
    run.template operator()<GGML_IQ2_XXS>();
    run.template operator()<GGML_IQ2_XS>();
    run.template operator()<GGML_IQ1_S>();
    run.template operator()<GGML_IQ2_S>();
    run.template operator()<GGML_IQ3_S>();
    run.template operator()<GGML_IQ3_XXS>();
    if (!only) check(exact == 77, "expected 77 bitwise comparisons");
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
