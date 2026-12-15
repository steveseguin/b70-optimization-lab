// Wave-20R Track A. Operator gate only, with deterministic synthetic XMX banks.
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
#ifdef TEST_GPU_MODE
constexpr int E = 5120, FF = 2304;
#endif
constexpr int experts = 64;
int checks = 0;

void check(bool ok, const char* message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}

// The first expert always has one hit on token zero. Stress cases beyond
// M*top_k size the kernel grid only, they cannot be real EP6 router outputs.
std::vector<Hit> routes(int m, int n) {
    std::vector<int> counts;
    if (m == 512) {
        // Four groups of 16 experts, each summing to 128 hits.
        for (int i = 0; i < 4; ++i)
            counts.insert(counts.end(), {1, 2, 3, 4, 4, 5, 6, 7, 8, 8, 9, 10, 12, 15, 16, 18});
    } else {
        counts.push_back(1);
        int left = n - 1;
        if (m == 8 && left >= 13) {
            counts.push_back(8);
            left -= 8;
        }
        if (m >= 3 && left >= 5) {
            counts.push_back(3);
            left -= 3;
        }
        for (int j = 0; m >= 2 && j < std::max(1, n / 10) && left >= 2; ++j) {
            counts.push_back(2);
            left -= 2;
        }
        counts.insert(counts.end(), left, 1);
    }
    std::vector<Hit> hits;
    for (int e = 0; e < int(counts.size()); ++e)
        for (int i = 0; i < counts[e]; ++i) {
            int j = int(hits.size());
            hits.push_back({j % m, j / m % dsv41_ep::kTopK, (e * 37) % experts, 0.125f + 0.015625f * (j % 6)});
        }
    check(int(hits.size()) == n && counts.size() <= experts, "route shape");
    return hits;
}

template<int R>
void slm() {
    using G = d::EsimdDsv41GateUpDpasKernel<GGML_IQ1_M, false, R, true, true, 16>;
    using D = d::EsimdDsv41DownScaleDpasKernel<GGML_IQ1_M, R, true, true, 2, true, 16>;
    static_assert(G::SLM_TOTAL_BYTES == 4096 + R * 512 && G::SLM_TOTAL_BYTES <= 16384);
    static_assert(D::SLM_TOTAL_BYTES == G::SLM_TOTAL_BYTES);
    std::array<int, 8 * R> writers{};
    for (int tid = 0; tid < 16; ++tid)
        for (int c = tid / 8; c < R; c += 2) ++writers[(tid % 8) * R + c];
    for (int n : writers) check(n == 1, "duplicate or missing A strip");
}

void cpu() {
    using G = d::EsimdDsv41GateUpDpasKernel<GGML_IQ1_M, false, 2, false, true, 4, 4>;
    using D = d::EsimdDsv41DownScaleDpasKernel<GGML_IQ2_XXS, 2>;
    static_assert(G::SLM_TOTAL_BYTES == 8192 && G::THREADS == 16 && D::SLM_TOTAL_BYTES == 4096);
    slm<4>(); slm<8>(); slm<16>();
    unsetenv("B70_DSV41_MOE_DPAS_KSPLIT");
    unsetenv("B70_DSV41_MOE_DPAS_WGN16");
    {
        dp::Dsv41MoeDpasWorkspace ws;
        check(!ws.ksplit && ws.wgn16, "default ksplit/wgn16 flags");
    }
    for (int ks : {0, 1}) {
        for (int wn : {0, 1}) {
            setenv("B70_DSV41_MOE_DPAS_KSPLIT", ks ? "1" : "0", 1);
            setenv("B70_DSV41_MOE_DPAS_WGN16", wn ? "1" : "0", 1);
            dp::Dsv41MoeDpasWorkspace ws;
            check(ws.ksplit == bool(ks), "ksplit flag");
            check(ws.wgn16 == bool(wn), "wgn16 flag");
        }
    }
    unsetenv("B70_DSV41_MOE_DPAS_KSPLIT");
    unsetenv("B70_DSV41_MOE_DPAS_WGN16");
    PageAlignedBuffer<uint8_t> stage;
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 512}) {
        for (int n : {1, 6, 12, 15, 30, 35, 64, 512}) {
            if ((m == 512) != (n == 512)) continue;
            auto hits = routes(m, n);
            auto base = dp::pack_dsv41_moe_meta(hits.data(), n, m, experts, stage, m == 512);
            auto p = dp::pack_dsv41_moe_meta(hits.data(), n, m, experts, stage, m == 512, true);
            check(!base.n_tiles_le2 && p.n_tiles == base.n_tiles && p.n_tiles_le4 == base.n_tiles_le4,
                  "disabled prefix or changed baseline buckets");
            auto o = d::compute_meta_offsets(p.n_tiles, p.stride());
            auto get = [&](size_t off, int i) { return reinterpret_cast<const int*>(stage.data() + off)[i]; };
            std::vector<int> seen(n);
            for (int u = 0; u < p.n_tiles; ++u) {
                const auto ec = p.use_inline ? p.gu_inl.exp_cnt[u] : 0u;
                const int count = p.use_inline ? int(ec >> 16) : get(o.cnt, u);
                const int expert = p.use_inline ? int(ec & 65535) : get(o.exp, u);
                check((m <= 8 && count <= 2) == (u < p.n_tiles_le2), "decode prefix");
                check((count <= 4) == (u < p.n_tiles_le4), "RC4 prefix");
                check((count > 8) == (u >= p.n_tiles - p.n_tiles_9to16), "RC16 suffix");
                for (int c = 0; c < count; ++c) {
                    int i = u * p.stride() + c;
                    int slot = p.use_inline ? p.dn_inl.slot[i] : get(o.slot, i);
                    check(unsigned(slot) < unsigned(n) && !seen[slot]++, "invalid scatter");
                    check(hits[slot].local_expert == expert, "expert mismatch");
                    if (p.use_inline) check(int(p.gu_inl.tok_slot[i] >> 16) == slot, "inline slot mismatch");
                }
            }
            check(std::accumulate(seen.begin(), seen.end(), 0) == n, "missing slot");
        }
    }
    std::printf("CPU checks=%d failures=0 SLM decode=8192/4096 prefill=6144/8192/12288\n", checks);
}

#ifdef TEST_GPU_MODE
int exact = 0, cosine_tests = 0, invariant = 0;
double min_cos = 1.0;

template<class T>
void compare(const std::vector<T>& ref, const std::vector<T>& got, bool split) {
    check(ref.size() == got.size(), "size");
    double aa = 0, ab = 0, bb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = float(ref[i]), b = float(got[i]);
        aa += a * a;
        ab += a * b;
        bb += b * b;
    }
    double cos = ab / std::sqrt(aa * bb);
    check(std::isfinite(cos) && cos >= 0.999999, "cosine or nonfinite");
    if (split) {
        min_cos = std::min(min_cos, cos);
        ++cosine_tests;
    } else {
        check(!std::memcmp(ref.data(), got.data(), ref.size() * sizeof(T)), "0-ULP parity");
        ++exact;
    }
}

template<class A, class B>
void abba(sycl::queue& q, const char* type, const char* op, int m, int hits,
          int tiles, int rc, int nt, A a, B b) {
    for (int i = 0; i < 2; ++i) { a(); b(); }
    q.wait_and_throw();
    auto time = [&](auto& run) {
        const auto start = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    };
    std::array<double, 12> x, y;
    for (int i = 0; i < 12; i += 2) {
        x[i] = time(a);
        y[i] = time(b);
        y[i + 1] = time(b);
        x[i + 1] = time(a);
    }
    auto median = [](auto& v) { std::sort(v.begin(), v.end()); return (v[5] + v[6]) / 2; };
    double ua = median(x), ub = median(y);
    std::printf("ABBA %s %s M=%d hits=%d tiles=%d base_RC=%d NT=%d %.3f -> %.3f us %.5fx %s%s\n",
        type, op, m, hits, tiles, rc, nt, ua, ub, ua / ub,
        ua >= (m == 512 ? 1.03 : 1.05) * ub ? "speed_pass" : "speed_reject",
        hits > m * dsv41_ep::kTopK ? " stress" : "");
}

template<uint32_t WT>
struct Fixture {
    static constexpr bool iq1 = WT == GGML_IQ1_M;
    static constexpr const char* name = iq1 ? "IQ1_M" : "IQ2_XXS";
    static constexpr size_t dw = size_t(E / 256) * FF * d::block_bytes(WT) / 4;
    DeviceContext& dev;
    sycl::queue& q;
    dp::Dsv41MoeDpasWorkspace ws;
    PageAlignedBuffer<uint8_t> stage;
    dp::Dsv41MoEDpasPreparedPlan p;
    const int32_t *exp, *cnt, *tok, *slot;
    const float* wt;
    uint32_t *gate, *up, *down;
    float* y;
    hf* yh;
    std::vector<hf> act0, half0, combined_half0;
    std::vector<float> float0, combined_float0;

    explicit Fixture(DeviceContext& device) : dev(device), q(dev.q) {
        ws.allocate(&dev, 512, 512, E, FF);
        y = dev.alloc_dev<float>(512 * E);
        yh = dev.alloc_dev<hf>(512 * E);
        std::mt19937 rng(140);
        std::vector<hf> x(512 * E);
        for (auto& a : x) a = hf(std::uniform_real_distribution<float>(-0.25f, 0.25f)(rng));
        q.memcpy(ws.d_x_hf, x.data(), x.size() * sizeof(hf)).wait_and_throw();
        // Generate directly in the repacked layout. Pin just the FP16
        // scale exponent bits and keep the codes and subscales independent.
        std::vector<uint32_t> bank(dw * experts);
        auto weights = [&] {
            for (auto& v : bank) v = rng();
            for (size_t i = 0; i < bank.size(); i += d::tile_dw<WT>()) {
                if constexpr (iq1) {
                    for (int j = 0; j < 16; ++j) {
                        auto& hi = bank[i + iq12_moe_dpas::kIq1mOffScalesDw + 16 + j];
                        hi = (hi & 0x0fff3fffu) | 0x20000000u;
                    }
                } else {
                    for (int j = 0; j < 8; ++j) {
                        auto& v = bank[i + iq12_moe_dpas::kIq2xxsOffDHw / 2 + j];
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

    void plan(int m, int n) {
        ws.ksplit = true;
        auto hits = routes(m, n);
        p = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), n, m, experts, ws, stage, false, m == 512);
        auto o = d::compute_meta_offsets(p.n_tiles, p.stride());
        auto ints = [&](size_t off) {
            return p.use_inline ? nullptr : reinterpret_cast<const int32_t*>(ws.d_meta + off);
        };
        exp = ints(o.exp); cnt = ints(o.cnt); tok = ints(o.tok); slot = ints(o.slot);
        wt = p.use_inline ? nullptr : reinterpret_cast<const float*>(ws.d_meta + o.wt);
    }

    template<class T>
    std::vector<T> read(const T* src, int width) {
        std::vector<T> v(size_t(p.n_hits) * width);
        q.memcpy(v.data(), src, v.size() * sizeof(T)).wait_and_throw();
        return v;
    }

    template<int R, bool SLM, int WN, int WK = 1>
    void gu(int off, int count) {
        constexpr bool packed = iq1 && (SLM || R == 2);
        using K = d::EsimdDsv41GateUpDpasKernel<WT, false, R, SLM, packed, WN, WK>;
        const auto lut = packed ? ws.d_packed2b : ws.lut_for<WT>();
        q.parallel_for(sycl::nd_range<2>({size_t(count), FF / 16 * WK}, {1, K::THREADS}),
            K{gate, up, ws.d_x_hf, lut, exp, cnt, tok, slot, p.gu_inl, ws.d_act_hf, nullptr,
              dw, FF, E, 10.0f, off, p.stride()});
    }

    template<int R, bool SLM, int WN, int NT, bool Half>
    void dn(int off, int count) {
        constexpr bool packed = iq1 && (SLM || R == 2);
        using K = d::EsimdDsv41DownScaleDpasKernel<WT, R, SLM, packed, NT, Half, WN>;
        const auto lut = packed ? ws.d_packed2b : ws.lut_for<WT>();
        q.parallel_for(sycl::nd_range<2>({size_t(count), E / 16 / NT}, {1, K::WG_N}),
            K{down, ws.d_act_hf, lut, exp, cnt, slot, wt, p.dn_inl, Half ? nullptr : y,
              dw, E, FF, off, p.stride(), Half ? yh : nullptr});
    }

    template<class T>
    void same_first(std::vector<T>& first, const std::vector<T>& values, int width) {
        if (first.empty()) first.assign(values.begin(), values.begin() + width);
        else {
            check(!std::memcmp(first.data(), values.data(), width * sizeof(T)), "M-invariance");
            ++invariant;
        }
    }

    template<int R>
    void decode(bool bench) {
        const int m = p.M, n = p.n_hits, k = p.n_tiles_le2, tail = p.n_tiles - k;
        check(k > 0 && (R == 8 || p.n_tiles_le4 == p.n_tiles), "unexpected decode mix");
        auto a = [&] { gu<R, false, 8>(0, p.n_tiles); };
        auto b = [&] {
            gu<2, false, 4, 4>(0, k);
            if (tail) gu<R, false, 8>(k, tail);
        };
        q.memset(ws.d_act_hf, 0xff, n * FF * sizeof(hf));
        a();
        auto ref = read(ws.d_act_hf, FF);
        q.memset(ws.d_act_hf, 0xff, n * FF * sizeof(hf));
        b();
        auto act = read(ws.d_act_hf, FF);
        compare(ref, act, true);
        same_first(act0, act, FF);
        if (bench) abba(q, name, "GateUp", m, n, k, R, 1, a, b);
        // Use identical reference activations for both DownScale arms.
        a();
        auto down_case = [&]<bool Half, class T>(T* dst, std::vector<T>& first) {
            auto da = [&] { dn<R, false, 8, 1, Half>(0, p.n_tiles); };
            auto db = [&] {
                dn<2, false, 8, 1, Half>(0, k);
                if (tail) dn<R, false, 8, 1, Half>(k, tail);
            };
            q.memset(dst, 0xff, n * E * sizeof(T));
            da();
            auto ref_y = read(dst, E);
            q.memset(dst, 0xff, n * E * sizeof(T));
            db();
            auto got = read(dst, E);
            compare(ref_y, got, false);
            same_first(first, got, E);
            if (bench) abba(q, name, Half ? "Down16" : "Down32", m, n, k, R, 1, da, db);
        };
        down_case.template operator()<false>(y, float0);
        down_case.template operator()<true>(yh, half0);
    }

    template<int R>
    void prefill(int off, int count) {
        check(count > 0, "empty prefill bucket");
        auto a = [&] { gu<R, true, 8>(off, count); };
        auto b = [&] { gu<R, true, 16>(off, count); };
        // Only this bucket writes. Zero untouched slots in both arms.
        q.memset(ws.d_act_hf, 0, 512 * FF * sizeof(hf));
        a();
        auto ref = read(ws.d_act_hf, FF);
        q.memset(ws.d_act_hf, 0, 512 * FF * sizeof(hf));
        b();
        compare(ref, read(ws.d_act_hf, FF), false);
        abba(q, name, "GateUp", 512, 512, count, R, 1, a, b);
        auto test = [&]<int NT, bool Half, class T>(T* dst) {
            auto da = [&] { dn<R, true, 8, NT, Half>(off, count); };
            auto db = [&] { dn<R, true, 16, NT, Half>(off, count); };
            q.memset(dst, 0, 512 * E * sizeof(T));
            da();
            auto ref_y = read(dst, E);
            q.memset(dst, 0, 512 * E * sizeof(T));
            db();
            compare(ref_y, read(dst, E), false);
            abba(q, name, Half ? "Down16" : "Down32", 512, 512, count, R, NT, da, db);
        };
        test.template operator()<1, false>(y);
        test.template operator()<1, true>(yh);
        test.template operator()<2, false>(y);
        test.template operator()<2, true>(yh);
    }

    // Exercise dispatch and the actual two-stage handoff as well as the
    // isolated operators. Decode A uses RC8 for every tile.
    template<class T>
    void combined(T* dst) {
        const bool slm = p.M == 512;
        constexpr bool half_out = std::is_same_v<T, hf>;
        auto run = [&](bool on) {
            ws.ksplit = ws.wgn16 = on;
            q.memset(ws.d_act_hf, 0xff, p.n_hits * FF * sizeof(hf));
            q.memset(dst, 0xff, p.n_hits * E * sizeof(T));
            auto bytes = [](auto* v) { return reinterpret_cast<const uint8_t*>(v); };
            check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up), WT,
                bytes(down), nullptr, half_out ? nullptr : y, nullptr, p, experts, FF, E, 10.0f,
                ws, ws.d_x_hf, slm, slm, half_out ? yh : nullptr), "production launch");
            return read(dst, E);
        };
        auto ref = run(false);
        auto got = run(true);
        compare(ref, got, !slm);
        if (!slm) {
            if constexpr (half_out) same_first(combined_half0, got, E);
            else same_first(combined_float0, got, E);
            auto act = read(ws.d_act_hf, FF);
            same_first(act0, act, FF);
            // Re-evaluate Down on the split GateUp output with the RC8 reference.
            dn<8, false, 8, 1, half_out>(0, p.n_tiles);
            compare(read(dst, E), got, false);
        }
    }

    void run() {
        for (int m = 1; m <= 8; ++m) {
            plan(m, 1);
            decode<8>(m == 1);
            if (m == 1) decode<4>(true);
            plan(m, m == 1 ? 6 : std::min(6 * m, 35));
            combined(y); combined(yh);
            decode<8>(false);
        }
        for (int m : {1, 5, 6}) {
            // The one-hit case was timed in the invariance sweep.
            for (int n = m == 1 ? 2 : 6; n <= (m == 1 ? 64 : 35); ++n) {
                plan(m, n);
                decode<8>(true);
                decode<4>(true);
            }
        }
        if constexpr (iq1) {
            plan(512, 512);
            check(p.stride() == 16, "expected a hybrid plan");
            combined(y); combined(yh);
            const int end8 = p.n_tiles - p.n_tiles_9to16;
            prefill<4>(0, p.n_tiles_le4);
            prefill<8>(p.n_tiles_le4, end8 - p.n_tiles_le4);
            prefill<16>(end8, p.n_tiles_9to16);
        }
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
    check(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (2ull << 30), "insufficient VRAM");
    std::puts("Card 4 PCI 0000:a3:00.0");
    DeviceContext dev(device, 4);
    Fixture<GGML_IQ1_M>(dev).run();
    Fixture<GGML_IQ2_XXS>(dev).run();
    std::printf("GPU checks=%d failures=0 exact=%d min_cos=%.12f cosine_tests=%d M_invariance=%d memcmp=0\n",
        checks, exact, min_cos, cosine_tests, invariant);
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
