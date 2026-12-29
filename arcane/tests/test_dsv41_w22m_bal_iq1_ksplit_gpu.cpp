// Wave-22M Track B: Card-5 Balanced I-quant DPAS scheduling gate.
// W22M on/off must be identical until a cell is promoted. DEC_KSPLIT is the
// pre-existing, format-wide WG_K=4 experiment measured by this standalone test.
#include "dsv41_plan_config.hpp"
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>

namespace {
using namespace b70;
namespace dp = b70::dsv41_moe_dpas;
#ifndef B70_SHARED_HOST_ONLY
namespace d = dp::detail;
using Hit = dsv41_ep::EpRankHit;
using hf = sycl::half;
#endif
constexpr int experts = 64;
int checks = 0;

void check(bool ok, const char* message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}

#ifndef B70_SHARED_HOST_ONLY
std::vector<Hit> inv_routes(int m) {
    static constexpr int shared[] = {3, 17, 40, 58};
    std::vector<Hit> hits;
    for (int t = 0; t < m; ++t) {
        for (int e : shared)
            hits.push_back({t, int(hits.size()) % dsv41_ep::kTopK, e, 0.25f - 0.03125f * e / 64});
        if (t) hits.push_back({t, 4, 20 + t, 0.125f});
    }
    return hits;
}

std::vector<Hit> ep_routes(int m, int draw) {
    const int n = m == 1 ? 4 : m == 2 ? 6 : m == 4 ? 8 : 12;
    std::mt19937 rng(9000 + 97 * m + draw);
    std::vector<Hit> hits;
    for (int j = 0; j < n; ++j) {
        const int t = j % m;
        int e;
        for (;;) {
            e = (j > 1 && rng() % 4 == 0) ? hits[rng() % hits.size()].local_expert : int(rng() % experts);
            bool dup = false;
            for (auto& h : hits) dup |= h.token_idx == t && h.local_expert == e;
            if (!dup) break;
        }
        hits.push_back({t, j / m % dsv41_ep::kTopK, e, 0.0625f + 0.03125f * (j % 5)});
    }
    return hits;
}
#endif // B70_SHARED_HOST_ONLY

[[maybe_unused]] void cpu() {
    unsetenv("B70_DSV41_MOE_DPAS_W22M");
    unsetenv("B70_DSV41_MOE_DEC_KSPLIT");
    check(dp::moe_dpas_w22m_enabled(b70::kernel_plan::dsv41_plan()), "W22M default on");
    {
        dp::Dsv41MoeDpasWorkspace ws;
        ws.apply_plan(b70::kernel_plan::dsv41_plan());
        check(ws.w22m && !ws.dec_ksplit, "workspace defaults");
    }
    setenv("B70_DSV41_MOE_DPAS_W22M", "0", 1);
    {
        dp::Dsv41MoeDpasWorkspace ws;
        ws.apply_plan(b70::kernel_plan::dsv41_plan());
        check(!ws.w22m && !ws.dec_ksplit, "W22M off baseline");
    }
    setenv("B70_DSV41_MOE_DPAS_W22M", "1", 1);
    {
        dp::Dsv41MoeDpasWorkspace ws;
        ws.apply_plan(b70::kernel_plan::dsv41_plan());
        check(ws.w22m && !ws.dec_ksplit, "W22M on no-op");
    }
    unsetenv("B70_DSV41_MOE_DPAS_W22M");
#ifndef B70_SHARED_HOST_ONLY
    PageAlignedBuffer<uint8_t> stage;
    for (int m = 1; m <= 8; ++m) {
        auto hits = inv_routes(m);
        auto p = dp::pack_dsv41_moe_meta(hits.data(), int(hits.size()), m, experts, stage, false, true);
        auto base = dp::pack_dsv41_moe_meta(hits.data(), int(hits.size()), m, experts, stage, false, false);
        check(p.use_inline && p.n_tiles == base.n_tiles && p.n_tiles_le4 == base.n_tiles_le4, "plan shape");
        check(p.n_tiles_le2 == (m <= 2 ? p.n_tiles : m - 1), "RC2 prefix count");
    }
    for (uint32_t t : {GGML_IQ1_S, GGML_IQ2_S, GGML_IQ2_XXS, GGML_IQ3_XXS, GGML_IQ2_XS})
        check(dp::is_dsv41_dpas_type(t), "Unsloth format coverage");
#endif // B70_SHARED_HOST_ONLY
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
constexpr int E = 5120, FF = 2304;
int exact = 0, invariant = 0, tails = 0;

const char* tname(uint32_t t) {
    switch (t) {
    case GGML_IQ1_S: return "IQ1_S"; case GGML_IQ2_XXS: return "IQ2_XXS";
    case GGML_IQ2_XS: return "IQ2_XS"; case GGML_IQ2_S: return "IQ2_S";
    default: return "IQ3_XXS";
    }
}

template<class T>
void same(const T* ref, const T* got, size_t n, const char* what) {
    if (std::memcmp(ref, got, n * sizeof(T))) {
        size_t i = 0;
        while (i < n && !std::memcmp(ref + i, got + i, sizeof(T))) ++i;
        std::fprintf(stderr, "0-ULP mismatch %s first=%zu/%zu\n", what, i, n);
        check(false, "0-ULP parity");
    }
    ++exact;
}

template<class T>
void tail(const std::vector<T>& v, size_t active, const char* what) {
    const auto* p = reinterpret_cast<const uint8_t*>(v.data()) + active * sizeof(T);
    const size_t bytes = (v.size() - active) * sizeof(T);
    for (size_t i = 0; i < bytes; ++i) if (p[i] != 0xff) check(false, what);
    ++tails;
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
    hf* yh;
    uint8_t* flush;
    static constexpr size_t kFlush = size_t(512) << 20;
    const char* name = tname(WT);

    explicit Fixture(DeviceContext& device) : dev(device), q(dev.q) {
        ws.apply_plan(b70::kernel_plan::dsv41_plan());
        ws.allocate(&dev, 8, 64, E, FF);
        yh = dev.alloc_dev<hf>(64 * E);
        flush = dev.alloc_dev<uint8_t>(kFlush);
        std::mt19937 rng(200 + WT);
        std::vector<hf> x(8 * E);
        for (auto& a : x) a = hf(std::uniform_real_distribution<float>(-0.25f, 0.25f)(rng));
        q.memcpy(ws.d_x_hf, x.data(), x.size() * sizeof(hf)).wait_and_throw();
        std::vector<uint32_t> bank(dw * experts);
        auto weights = [&] {
            for (auto& v : bank) v = rng();
            for (size_t i = 0; i < bank.size(); i += d::tile_dw<WT>()) {
                if constexpr (WT == GGML_IQ1_S) {
                    for (int j = 0; j < 8; ++j) {
                        auto& v = bank[i + iq12_moe_dpas::kIq1sOffDHw / 2 + j];
                        v = (v & 0x03ff03ffu) | 0x10001000u;
                    }
                } else {
                    size_t off_hw = 0;
                    if constexpr (WT == GGML_IQ2_XXS) off_hw = iq12_moe_dpas::kIq2xxsOffDHw;
                    else if constexpr (WT == GGML_IQ2_XS) off_hw = iq12_moe_dpas::kIq2xsOffDHw;
                    else if constexpr (WT == GGML_IQ2_S) off_hw = iq12_moe_dpas::kIq2sOffDHw;
                    else off_hw = iq3_moe_dpas::kIq3xxsOffDHw;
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

    void plan(const std::vector<Hit>& hits, int m) {
        p = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), int(hits.size()), m, experts, ws, stage);
        check(p.use_inline, "decode plan inline");
    }

    static const uint8_t* bytes(const void* v) { return reinterpret_cast<const uint8_t*>(v); }

    void launch() {
        check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up), WT, bytes(down),
            nullptr, nullptr, nullptr, p, experts, FF, E, 10.0f, ws, ws.d_x_hf, false, true, yh),
            "production launch");
    }

    template<class T>
    std::vector<T> read(const T* src, int width) {
        std::vector<T> v(size_t(64) * width);
        q.memcpy(v.data(), src, v.size() * sizeof(T)).wait_and_throw();
        return v;
    }

    struct Out { std::vector<hf> act, y; };

    Out run(const std::vector<Hit>& hits, int m, bool dec, bool w22m) {
        ws.dec_ksplit = dec;
        ws.ksplit = false;
        ws.w22m = w22m;
        plan(hits, m);
        q.memset(ws.d_act_hf, 0xff, 64 * FF * sizeof(hf));
        q.memset(yh, 0xff, 64 * E * sizeof(hf));
        launch();
        Out o{read(ws.d_act_hf, FF), read(yh, E)};
        tail(o.act, size_t(p.n_hits) * FF, "act kTail sentinel");
        tail(o.y, size_t(p.n_hits) * E, "down kTail sentinel");
        return o;
    }

    void invariance() {
        Out first_base{}, first_dec{};
        for (int m = 1; m <= 8; ++m) {
            auto hits = inv_routes(m);
            Out off = run(hits, m, false, false);
            Out on = run(hits, m, false, true);
            same(off.act.data(), on.act.data(), size_t(p.n_hits) * FF, "W22M off/on act");
            same(off.y.data(), on.y.data(), size_t(p.n_hits) * E, "W22M off/on down");
            Out dec = run(hits, m, true, false);
            if (m == 1) { first_base = on; first_dec = dec; }
            else {
                same(first_base.act.data(), on.act.data(), 4 * FF, "baseline act M-invariance");
                same(first_base.y.data(), on.y.data(), 4 * E, "baseline down M-invariance");
                same(first_dec.act.data(), dec.act.data(), 4 * FF, "DEC act M-invariance");
                same(first_dec.y.data(), dec.y.data(), 4 * E, "DEC down M-invariance");
                invariant += 4;
            }
        }
        std::printf("INVARIANCE %s M=1..8 W22M=0/1 exact DEC=1 exact memcmp=0 kTail=0xff\n", name);
    }

    template<int R, int WN, int WK>
    void gu_bucket(int off, int count) {
        if (!count) return;
        constexpr bool packed = iq1 && WK == 4;
        using K = d::EsimdDsv41GateUpDpasKernel<WT, false, R, false, packed, WN, WK>;
        const auto lut = packed ? ws.d_packed2b : ws.lut_for<WT>();
        const size_t groups = (size_t(FF / 16) + WN - 1) / WN;
        q.parallel_for(sycl::nd_range<2>({size_t(count), groups * K::THREADS}, {1, size_t(K::THREADS)}),
            K{gate, up, ws.d_x_hf, lut, nullptr, nullptr, nullptr, nullptr, p.gu_inl,
              ws.d_act_hf, nullptr, dw, FF, E, 10.0f, off, p.stride()});
    }

    void gu_only(bool dec) {
        ws.dec_ksplit = dec;
        if (!dec) {
            gu_bucket<4, 8, 1>(0, p.n_tiles_le4);
            gu_bucket<8, 8, 1>(p.n_tiles_le4, p.n_tiles - p.n_tiles_le4);
        } else {
            const int le2 = p.n_tiles_le2, le4 = std::max(le2, p.n_tiles_le4);
            gu_bucket<2, 4, 4>(0, le2);
            gu_bucket<4, 4, 4>(le2, le4 - le2);
            gu_bucket<8, 4, 4>(le4, p.n_tiles - le4);
        }
    }

    void dn_only() {
        using K = d::EsimdDsv41DownScaleDpasKernel<WT, 4, false, false, 1, true, 8>;
        using K8 = d::EsimdDsv41DownScaleDpasKernel<WT, 8, false, false, 1, true, 8>;
        if (p.n_tiles_le4)
            q.parallel_for(sycl::nd_range<2>({size_t(p.n_tiles_le4), size_t(E / 16)}, {1, 8}),
                K{down, ws.d_act_hf, ws.lut_for<WT>(), nullptr, nullptr, nullptr, nullptr, p.dn_inl,
                  nullptr, dw, E, FF, 0, p.stride(), yh});
        if (p.n_tiles > p.n_tiles_le4)
            q.parallel_for(sycl::nd_range<2>({size_t(p.n_tiles - p.n_tiles_le4), size_t(E / 16)}, {1, 8}),
                K8{down, ws.d_act_hf, ws.lut_for<WT>(), nullptr, nullptr, nullptr, nullptr, p.dn_inl,
                   nullptr, dw, E, FF, p.n_tiles_le4, p.stride(), yh});
    }

    double time_pass(const char* pass, int m, int arm, const auto& op) {
        auto one = [&](int i) {
            plan(ep_routes(m, i), m);
            q.memset(flush, i & 0xff, kFlush);
            q.wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            op();
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        };
        one(0); one(1);
        std::array<double, 6> times{};
        for (int i = 0; i < 6; ++i) times[i] = one(i + 2);
        std::sort(times.begin(), times.end());
        const double us = (times[2] + times[3]) / 2;
        std::printf("BENCH type=%s M=%d arm=%d pass=%s us=%.3f ring_MiB=%zu samples=6\n",
                    name, m, arm, pass, us, kFlush >> 20);
        return us;
    }

    void bench(int m, int arm) {
        ws.dec_ksplit = arm != 0;
        ws.w22m = false;
        time_pass("E2E", m, arm, [&] { ws.dec_ksplit = arm != 0; launch(); });
        time_pass("GateUp", m, arm, [&] { gu_only(arm != 0); });
        // Down is unchanged by the candidate; use the candidate plan on both arms.
        time_pass("Down", m, arm, [&] { dn_only(); });
        std::printf("BENCH_DONE type=%s M=%d arm=%d failures=0\n", name, m, arm);
    }
};

void gpu(const char* bench_type, int bench_m, int arm) {
    auto env = [](const char* k) { return std::string(std::getenv(k) ? std::getenv(k) : ""); };
    check(env("ZE_AFFINITY_MASK") == "5" && env("ONEAPI_DEVICE_SELECTOR") == "level_zero:0",
          "requires masked physical Card 5");
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(devices.size() == 1, "expected exactly one masked GPU");
    const auto& device = devices.front();
    check(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
          device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
          device.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
          "wrong PCI device");
    check(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (4ull << 30), "insufficient VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0");
    auto run = [&]<uint32_t WT>() {
        if (bench_type && std::string(bench_type) != tname(WT)) return;
        DeviceContext dev(device, 5);
        Fixture<WT> f(dev);
        if (bench_type) f.bench(bench_m, arm); else f.invariance();
    };
    run.template operator()<GGML_IQ1_S>();
    run.template operator()<GGML_IQ2_S>();
    run.template operator()<GGML_IQ2_XXS>();
    run.template operator()<GGML_IQ3_XXS>();
    run.template operator()<GGML_IQ2_XS>();
    if (bench_type) check(bench_m == 1 || bench_m == 2 || bench_m == 4 || bench_m == 6 || bench_m == 8,
                          "invalid benchmark M");
    std::printf("GPU checks=%d failures=0 exact=%d M_invariance=%d memcmp=0 kTail=%d\n",
                checks, exact, invariant, tails);
}
#endif
} // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef TEST_GPU_MODE
    const char* type = nullptr;
    int m = 0, arm = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.starts_with("--bench=")) type = argv[i] + 8;
        else if (a.starts_with("--m=")) m = std::atoi(argv[i] + 4);
        else if (a.starts_with("--arm=")) arm = std::atoi(argv[i] + 6);
        else throw std::invalid_argument("unknown argument");
    }
    if ((type && (arm < 0 || arm > 1)) || (!type && argc != 1)) throw std::invalid_argument("invalid GPU mode");
    gpu(type, m, arm);
#else
    (void)argv;
    check(argc == 1, "host mode takes no arguments");
    cpu();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
