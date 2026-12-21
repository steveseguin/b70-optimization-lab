// Wave-25K Track A: Card-4 cold-DRAM ABBA of the s32 EP routed MoE (per-rank XMX I-quant GateUp + DownScale).
// Realistic EP6 per-rank loads: M=16 (16 hits / 14 tiles), M=32 (32 / 24), M=64 (64 / 40), heavy 1-2 hit tail.
// Each timed sample = prepare (pack + async pageable d_meta H2D, as the graph does) + launch + wait, after a
// 256 MiB memset flush. Variants vs the Wave-25J graph rule (use_slm_a = M >= 16, rc4 per graph):
//   noslm    : use_slm_a = false (graph rc4 rule re-evaluated)
//   rc4flip  : use_slm_a = true, rc4 inverted
//   metafree : launch only on a plan uploaded once (upper bound of any inline-metadata change)
// Outputs (FP16 combine rows) are compared bit for bit against the baseline.
// icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -Wno-overriding-option
//      -fsycl-targets=intel_gpu_bmg_g31 -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders
//      -DTEST_GPU_MODE arcane/tests/test_w25k_dsv41_s32_ep_moe_gpu.cpp -o /mnt/fast-ai/tmp/w25k_a/s32_moe_gpu
// ONEAPI_DEVICE_SELECTOR=level_zero:4 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 timeout 600 /mnt/fast-ai/tmp/w25k_a/s32_moe_gpu
// (system NEO; under LD_LIBRARY_PATH=/mnt/fast-ai/neo-26.44/... the first GateUp enqueue aborts in NEO
//  command_stream_receiver.cpp:1230 on 2026-12-21, no kernel-log fault; not investigated in W25K).
// Wave-25K result: every variant 0-ULP; at M=32/64 all tie or lose; prepare (pack + async pageable H2D) costs
// ~1.1-1.3 us host time and metafree moves GPU latency 0-1%, so inline metadata cannot reach 1.03x.
// Only IQ2_XS M=16 non-SLM-A RC4 won (1.145x / 1.144x) -> B70_DSV41_MOE_S32_FAST in deepseek41_graph.hpp.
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
int checks = 0, exact = 0;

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

const char* tname(uint32_t t) {
    switch (t) {
    case GGML_IQ1_S: return "IQ1_S"; case GGML_IQ1_M: return "IQ1_M"; case GGML_IQ2_XXS: return "IQ2_XXS";
    default: return "IQ2_XS";
    }
}

template<class A, class B>
double abba(sycl::queue& q, A a, B b, double& ua, double& ub) {
    for (int i = 0; i < 3; ++i) { a(); b(); }
    q.wait_and_throw();
    auto time = [&](auto& run) {
        q.memset(flush_buf, 0x5a, kFlush).wait_and_throw();
        const auto start = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    };
    constexpr int N = 24;
    std::array<double, N> x, y;
    for (int i = 0; i < N; i += 2) {
        x[i] = time(a); y[i] = time(b); y[i + 1] = time(b); x[i + 1] = time(a);
    }
    auto median = [](auto& v) { std::sort(v.begin(), v.end()); return (v[N / 2 - 1] + v[N / 2]) / 2; };
    ua = median(x); ub = median(y);
    return ua / ub;
}

struct Row { const char* fmt; int m; int tiles; const char* var; double base_us, var_us, ratio; const char* parity; };
std::vector<Row> rows;

template<uint32_t WT>
struct Fixture {
    static constexpr size_t dw = size_t(E / 256) * FF * d::block_bytes(WT) / 4;
    static constexpr size_t dw_dn = size_t(FF / 256) * E * d::block_bytes(WT) / 4;
    DeviceContext& dev;
    sycl::queue& q;
    dp::Dsv41MoeDpasWorkspace ws, ws2;
    PageAlignedBuffer<uint8_t> stage, stage2;
    uint32_t *gate, *up, *down;
    hf *xh, *yh;
    const char* name = tname(WT);

    explicit Fixture(DeviceContext& device) : dev(device), q(dev.q) {
        ws.allocate(&dev, 64, 64, E, FF);
        ws2.allocate(&dev, 64, 64, E, FF);
        stage.resize(128 << 10);
        stage2.resize(128 << 10);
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

    // Mirrors deepseek41_graph.hpp run_local_experts (Wave-25J) rc4 selection.
    bool graph_rc4(bool slm) const {
        const bool m16_ok = dp::supports_m16(WT, WT, slm, ws.m16_all);
        const bool iq1_rc4_ok = slm && ws.packed_lut && dp::is_iq1(WT);
        return (iq1_rc4_ok || (ws.m16_all && m16_ok)) ? true : false;
    }

    void run(dp::Dsv41MoeDpasWorkspace& w, PageAlignedBuffer<uint8_t>& st, const std::vector<Hit>& h, int m,
             bool slm, bool rc4) {
        auto p = dp::prepare_dsv41_routed_moe_dpas_meta(q, h.data(), int(h.size()), m, experts, w, st, true,
                                                        dp::supports_m16(WT, WT, slm, w.m16_all));
        check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up), WT, bytes(down),
            nullptr, nullptr, nullptr, p, experts, FF, E, 10.0f, w, xh, slm, rc4, yh), "launch");
    }

    std::vector<hf> out(int m, auto&& fn) {
        q.memset(yh, 0xff, size_t(m) * E * sizeof(hf)).wait_and_throw();
        fn();
        q.wait_and_throw();
        std::vector<hf> v(size_t(m) * E);
        q.memcpy(v.data(), yh, v.size() * sizeof(hf)).wait_and_throw();
        return v;
    }

    void go() {
        for (int m : {16, 32, 64}) {
            const auto h = routes(m, 0);
            PageAlignedBuffer<uint8_t> tmp;
            const auto shape = dp::pack_dsv41_moe_meta(h.data(), m, m, experts, tmp, false);
            const bool rc4_base = graph_rc4(true);
            const bool rc4_noslm = graph_rc4(false);
            auto base = [&] { run(ws, stage, h, m, true, rc4_base); };
            const auto ref = out(m, base);
            struct V { const char* n; std::function<void()> f; };
            // metafree: a plan uploaded once on ws2, launched repeatedly (no pack, no upload).
            auto pf = dp::prepare_dsv41_routed_moe_dpas_meta(q, h.data(), m, m, experts, ws2, stage2, false,
                                                             dp::supports_m16(WT, WT, true, ws2.m16_all));
            std::vector<V> vars = {
                {"noslm", [&] { run(ws, stage, h, m, false, rc4_noslm); }},
                {"rc4flip", [&] { run(ws, stage, h, m, true, !rc4_base); }},
                {"noslm_rc4flip", [&] { run(ws, stage, h, m, false, !rc4_noslm); }},
                {"metafree", [&] {
                    check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up), WT, bytes(down),
                        nullptr, nullptr, nullptr, pf, experts, FF, E, 10.0f, ws2, xh, true, rc4_base, yh), "mf");
                }},
            };
            {
                // Host enqueue cost (no wait): pack + async pageable d_meta upload, then the kernel enqueues.
                std::array<double, 32> tp{}, tl{};
                for (int i = 0; i < 32; ++i) {
                    q.wait_and_throw();
                    const auto t0 = std::chrono::steady_clock::now();
                    auto p = dp::prepare_dsv41_routed_moe_dpas_meta(q, h.data(), m, m, experts, ws, stage, true,
                                                                    dp::supports_m16(WT, WT, true, ws.m16_all));
                    const auto t1 = std::chrono::steady_clock::now();
                    dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up), WT, bytes(down),
                        nullptr, nullptr, nullptr, p, experts, FF, E, 10.0f, ws, xh, true, rc4_base, yh);
                    const auto t2 = std::chrono::steady_clock::now();
                    tp[size_t(i)] = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    tl[size_t(i)] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                }
                q.wait_and_throw();
                std::sort(tp.begin(), tp.end()); std::sort(tl.begin(), tl.end());
                std::printf("HOSTENQ %s M=%d tiles=%d prepare(pack+async H2D)=%.2f us launch_enqueue=%.2f us (median of 32)\n",
                            name, m, shape.n_tiles, (tp[15] + tp[16]) / 2, (tl[15] + tl[16]) / 2);
            }
            for (auto& v : vars) {
                const auto got = out(m, v.f);
                const bool same = std::memcmp(ref.data(), got.data(), ref.size() * sizeof(hf)) == 0;
                double mx = 0;
                for (size_t i = 0; i < ref.size(); ++i) mx = std::max(mx, double(std::fabs(float(ref[i]) - float(got[i]))));
                if (same) ++exact;
                check(same, "variant parity mismatch");
                double ua, ub;
                const double r = abba(q, base, v.f, ua, ub);
                std::printf("ABBA %s M=%d tiles=%d inline=%d rc4base=%d %-14s %.2f -> %.2f us %.4fx parity=%s maxabs=%.3g\n",
                            name, m, shape.n_tiles, int(shape.use_inline), int(rc4_base), v.n, ua, ub, r,
                            same ? "0-ULP" : "DIFF", mx);
                rows.push_back({name, m, shape.n_tiles, v.n, ua, ub, r, same ? "0-ULP" : "DIFF"});
            }
        }
    }
};

void gpu() {
    auto env = [](const char* k) { return std::string(std::getenv(k) ? std::getenv(k) : ""); };
    check(env("ONEAPI_DEVICE_SELECTOR") == "level_zero:4", "requires physical Card 4 selector");
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(devices.size() == 1, "exactly one visible GPU");
    sycl::device device = devices[0];
    const auto pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("Card 4 PCI %s %s\n", pci.c_str(), device.get_info<sycl::info::device::name>().c_str());
    check(pci == "0000:a3:00.0", "wrong PCI device (Card 4 = 0000:a3:00.0)");
    check(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (4ull << 30), "insufficient VRAM");
    const char* only = std::getenv("W25K_ONLY");
    auto run = [&]<uint32_t WT>() {
        if (only && std::string(only) != tname(WT)) { std::printf("SKIPPED %s (W25K_ONLY)\n", tname(WT)); return; }
        DeviceContext dev(device, 4);
        flush_buf = dev.alloc_dev<uint8_t>(kFlush);
        Fixture<WT>(dev).go();
    };
    run.template operator()<GGML_IQ2_XXS>();
    run.template operator()<GGML_IQ1_M>();
    run.template operator()<GGML_IQ1_S>();
    run.template operator()<GGML_IQ2_XS>();
    std::printf("\n%-8s %3s %5s %-14s %9s %9s %8s %s\n", "fmt", "M", "tiles", "variant", "base_us", "var_us", "speedup", "parity");
    for (auto& r : rows)
        std::printf("%-8s %3d %5d %-14s %9.2f %9.2f %8.4f %s\n", r.fmt, r.m, r.tiles, r.var, r.base_us, r.var_us, r.ratio, r.parity);
    std::printf("GPU checks=%d exact=%d\n", checks, exact);
}
#endif
} // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef TEST_GPU_MODE
    gpu();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
