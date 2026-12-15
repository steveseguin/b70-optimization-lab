// Wave-20T Track A. Uniform WG_K=4 GateUp K-split for every M<=8 decode tile
// (RC 2/4/8, all seven DSV41 I-quants; B70_DSV41_MOE_DEC_KSPLIT). Operator gate
// with deterministic synthetic XMX banks, plus a test-local DownScale WG_K=3 probe.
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

// Invariance route: token 0 hits experts {3, 17, 40, 58}; every other token
// t < M also hits the same four, so each shared tile holds exactly M rows
// (RC2 for M<=2, RC4 for 3..4, RC8 for 5..8). Others add one private expert.
std::vector<Hit> inv_routes(int m) {
    static constexpr int shared[] = {3, 17, 40, 58};
    std::vector<Hit> hits;
    for (int t = 0; t < m; ++t) {
        for (int e : shared) hits.push_back({t, int(hits.size()) % dsv41_ep::kTopK, e, 0.25f - 0.03125f * e / 64});
        if (t) hits.push_back({t, 4, 20 + t, 0.125f});
    }
    return hits;
}

// Realistic EP6 decode/verify rank loads: M=1 -> 4 hits, 2 -> 6, 4 -> 8, 6 -> 12,
// spread over the 64 local experts with mild sharing (seeded, rotates per draw).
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

template<uint32_t WT>
void slm_sizes() {
    constexpr bool packed = dp::is_iq1(WT);
    constexpr uint32_t lut = packed ? 4096u : uint32_t(d::lut_dw_for<WT>()) * 4u;
    using G2 = d::EsimdDsv41GateUpDpasKernel<WT, false, 2, false, packed, 4, 4>;
    using G4 = d::EsimdDsv41GateUpDpasKernel<WT, false, 4, false, packed, 4, 4>;
    using G8 = d::EsimdDsv41GateUpDpasKernel<WT, false, 8, false, packed, 4, 4>;
    using G8n2 = d::EsimdDsv41GateUpDpasKernel<WT, false, 8, false, packed, 2, 4>;
    static_assert(G2::THREADS == 16 && G8n2::THREADS == 8);
    static_assert(G2::SLM_TOTAL_BYTES == lut + 2 * 16 * 2 * 64);
    static_assert(G4::SLM_TOTAL_BYTES == lut + 2 * 16 * 4 * 64);
    static_assert(G8::SLM_TOTAL_BYTES == lut + 2 * 16 * 8 * 64 && G8::SLM_TOTAL_BYTES <= 32768u);
    static_assert(G8n2::SLM_TOTAL_BYTES == lut + 2 * 8 * 8 * 64);
    // Partials region [lut, lut + 2*THREADS*PARTIAL) is in bounds for the highest thread.
    static_assert(lut + (G8::THREADS - 1) * 2u * G8::PARTIAL_BYTES + 2u * G8::PARTIAL_BYTES == G8::SLM_TOTAL_BYTES);
    std::printf("SLM type=%u WK4 RC2=%u RC4=%u RC8(WN4)=%u RC8(WN2)=%u B\n", WT,
                G2::SLM_TOTAL_BYTES, G4::SLM_TOTAL_BYTES, G8::SLM_TOTAL_BYTES, G8n2::SLM_TOTAL_BYTES);
}

void cpu() {
    slm_sizes<GGML_IQ1_S>(); slm_sizes<GGML_IQ1_M>(); slm_sizes<GGML_IQ2_XXS>(); slm_sizes<GGML_IQ2_XS>();
    slm_sizes<GGML_IQ2_S>(); slm_sizes<GGML_IQ3_XXS>(); slm_sizes<GGML_IQ3_S>();
    // Legacy W20R RC2 split sizes are unchanged.
    static_assert(d::EsimdDsv41GateUpDpasKernel<GGML_IQ1_M, false, 2, false, true, 4, 4>::SLM_TOTAL_BYTES == 8192);
    unsetenv("B70_DSV41_MOE_DEC_KSPLIT");
    unsetenv("B70_DSV41_MOE_DPAS_KSPLIT");
    // Opt-in after the Card 4 ABBA (M=1 loss on every format).
    check(!dp::moe_dpas_dec_ksplit_enabled(), "default dec_ksplit off");
    { dp::Dsv41MoeDpasWorkspace ws; check(!ws.dec_ksplit && !ws.ksplit, "workspace defaults"); }
    setenv("B70_DSV41_MOE_DEC_KSPLIT", "1", 1);
    { dp::Dsv41MoeDpasWorkspace ws; check(ws.dec_ksplit, "workspace opt-in"); }
    setenv("B70_DSV41_MOE_DEC_KSPLIT", "0", 1);
    { dp::Dsv41MoeDpasWorkspace ws; check(!ws.dec_ksplit, "workspace explicit off"); }
    setenv("B70_DSV41_MOE_DPAS_KSPLIT", "1", 1);
    { dp::Dsv41MoeDpasWorkspace ws; check(!ws.dec_ksplit && ws.ksplit, "legacy ksplit with dec off"); }
    unsetenv("B70_DSV41_MOE_DEC_KSPLIT");
    unsetenv("B70_DSV41_MOE_DPAS_KSPLIT");
    PageAlignedBuffer<uint8_t> stage;
    for (int m = 1; m <= 8; ++m) {
        auto hits = inv_routes(m);
        auto p = dp::pack_dsv41_moe_meta(hits.data(), int(hits.size()), m, experts, stage, false, true);
        auto base = dp::pack_dsv41_moe_meta(hits.data(), int(hits.size()), m, experts, stage, false, false);
        check(p.use_inline && p.n_tiles == base.n_tiles && p.n_tiles_le4 == base.n_tiles_le4, "plan shape");
        check(p.n_tiles_le2 == (m <= 2 ? p.n_tiles : m - 1), "RC2 prefix count");
        for (int u = 0; u < p.n_tiles; ++u) {
            const int c = int(p.gu_inl.exp_cnt[u] >> 16);
            check((c <= 2) == (u < p.n_tiles_le2) && (c <= 4) == (u < p.n_tiles_le4), "bucket order");
        }
    }
    for (int m : {1, 2, 4, 6})
        for (int draw = 0; draw < 64; ++draw) {
            auto hits = ep_routes(m, draw);
            auto p = dp::pack_dsv41_moe_meta(hits.data(), int(hits.size()), m, experts, stage, false, true);
            check(p.use_inline && p.n_tiles <= int(hits.size()), "EP6 decode plan");
        }
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
constexpr int E = 5120, FF = 2304;
int exact = 0, invariant = 0, cos_tests = 0;
double min_cos = 1.0;

template<class T>
void same(const T* ref, const T* got, size_t n, const char* what) {
    if (std::memcmp(ref, got, n * sizeof(T))) {
        size_t i = 0, bad = 0;
        while (!std::memcmp(ref + i, got + i, sizeof(T))) ++i;
        for (size_t j = i; j < n; ++j) bad += std::memcmp(ref + j, got + j, sizeof(T)) != 0;
        std::fprintf(stderr, "0-ULP mismatch: %s first=%zu bad=%zu/%zu ref=%.9g got=%.9g\n", what, i, bad, n,
                     double(float(ref[i])), double(float(got[i])));
        check(false, "0-ULP parity");
    }
    ++exact;
}

template<class T>
void cosine(const std::vector<T>& ref, const std::vector<T>& got) {
    check(ref.size() == got.size(), "size");
    double aa = 0, ab = 0, bb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = float(ref[i]), b = float(got[i]);
        check(std::isfinite(a) && std::isfinite(b), "nonfinite");
        aa += a * a; ab += a * b; bb += b * b;
    }
    const double c = ab / std::sqrt(aa * bb);
    check(aa > 0 && c >= 0.99999, "cosine");
    min_cos = std::min(min_cos, c);
    ++cos_tests;
}

const char* tname(uint32_t t) {
    switch (t) {
    case GGML_IQ1_S: return "IQ1_S"; case GGML_IQ1_M: return "IQ1_M"; case GGML_IQ2_XXS: return "IQ2_XXS";
    case GGML_IQ2_XS: return "IQ2_XS"; case GGML_IQ2_S: return "IQ2_S"; case GGML_IQ3_XXS: return "IQ3_XXS";
    default: return "IQ3_S";
    }
}

// Test-local DownScale probe: !USE_SLM_A, NT=1, K split over WG_K parts with the
// same ascending-part fold as the GateUp kernel. Mirrors EsimdDsv41DownScaleDpasKernelImpl.
template <uint32_t WType, int RC, bool Packed, int WG_N, int WG_K, bool OUT_FP16>
struct DnKsplitProbe {
    static constexpr int LUT_DW = Packed ? 1024 : d::lut_dw_for<WType>();
    static constexpr size_t TILE_DW = d::tile_dw<WType>();
    static constexpr uint32_t LUT_BYTES = uint32_t(LUT_DW) * 4u;
    static constexpr int THREADS = WG_N * WG_K;
    static constexpr uint32_t PARTIAL_BYTES = RC * 16 * sizeof(float);
    static constexpr uint32_t SLM_TOTAL_BYTES = LUT_BYTES + THREADS * PARTIAL_BYTES;
    static_assert(SLM_TOTAL_BYTES <= 32768u);
    const uint32_t* W_down;
    const hf* act_hf;
    const uint32_t* grid_lut;
    d::InlineDnMeta12 inl;
    float* out;
    hf* out_hf;
    size_t exp_dw;
    int E_, FF_;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::slm_init<SLM_TOTAL_BYTES>();
        const int u_blk = int(it.get_group(0));
        const int loc_flat = int(it.get_local_id(1));
        const int part = loc_flat / WG_N, lane = loc_flat % WG_N;
        if (part == 0) iq3_moe_dpas::load_lut_slm<LUT_DW, WG_N>(grid_lut, lane);
        es::barrier();
        const int wg_n = int(it.get_group(1)) * WG_N + lane;
        const int n0 = wg_n * 16;
        int le = 0, cnt = 0;
        es::simd<int32_t, 8> slots = 0;
        es::simd<float, 8> wts = 0.0f;
        #pragma unroll
        for (int k = 0; k < d::kInlineMaxTiles; ++k) {
            if (u_blk == k) {
                const uint32_t ec = inl.exp_cnt[k];
                le = int(ec & 0xFFFFu);
                cnt = int(ec >> 16u);
                #pragma unroll
                for (int c = 0; c < 8; ++c) { slots[c] = int32_t(inl.slot[k * 8 + c]); wts[c] = inl.wt[k * 8 + c]; }
            }
        }
        const int nb = FF_ / 256;
        const uint32_t* w_exp = W_down + size_t(le) * exp_dw;
        es::simd<float, RC * 16> acc = 0.0f, acc1 = 0.0f;
        #pragma nounroll
        for (int b = part; b < nb; b += WG_K) {
            const uint32_t* tile = w_exp + (size_t(wg_n) * nb + b) * TILE_DW;
            auto load_a = [&](int blk32, es::simd<hf, RC * 16>& a0, es::simd<hf, RC * 16>& a1) SYCL_ESIMD_FUNCTION {
                d::load_act_rows_32<hf, true, RC>(act_hf, FF_, blk32 * 32, cnt, slots, a0, a1);
            };
            if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType))
                d::eval_iq12_tile_rc<WType, false, RC, Packed>(tile, nullptr, b, load_a, acc, acc1);
            else
                d::eval_iq3_tile<WType, false, RC>(tile, nullptr, b, load_a, acc, acc1);
        }
        if constexpr (WG_K > 1) {
            const uint32_t off = LUT_BYTES + uint32_t(loc_flat) * PARTIAL_BYTES;
            es::slm_block_store<float, RC * 16>(off, acc);
            es::barrier();
            if (part != 0) return;
            #pragma unroll
            for (int i = 1; i < WG_K; ++i) acc += es::slm_block_load<float, RC * 16>(off + i * WG_N * PARTIAL_BYTES);
        }
        const int n_out = cnt < RC ? cnt : RC;
        for (int c = 0; c < n_out; ++c) {
            const int slot = slots[c];
            const es::simd<float, 16> y = acc.template select<16, 1>(c * 16) * wts[c];
            if constexpr (OUT_FP16)
                es::block_store<hf, 16>(out_hf + size_t(slot) * E_ + n0, es::simd<hf, 16>(es::min(es::max(y, -65504.0f), 65504.0f)));
            else
                es::block_store<float, 16>(out + size_t(slot) * E_ + n0, y);
        }
    }
};

template<uint32_t WT>
struct Fixture {
    static constexpr bool iq1 = dp::is_iq1(WT);
    static constexpr size_t dw = size_t(E / 256) * FF * d::block_bytes(WT) / 4;
    static constexpr size_t dw_dn = size_t(FF / 256) * E * d::block_bytes(WT) / 4;
    DeviceContext& dev;
    sycl::queue& q;
    dp::Dsv41MoeDpasWorkspace ws;
    PageAlignedBuffer<uint8_t> stage;
    dp::Dsv41MoEDpasPreparedPlan p;
    uint32_t *gate, *up, *down;
    float* y;
    hf* yh;
    uint8_t* flush;
    static constexpr size_t kFlush = size_t(512) << 20;
    const char* name = tname(WT);

    explicit Fixture(DeviceContext& device) : dev(device), q(dev.q) {
        ws.allocate(&dev, 8, 64, E, FF);
        y = dev.alloc_dev<float>(64 * E);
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
        check(dw == dw_dn, "square bank");
    }

    void plan(const std::vector<Hit>& hits, int m, bool allow_noninline = false) {
        p = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), int(hits.size()), m, experts, ws, stage);
        check(allow_noninline || p.use_inline, "decode plan inline");
    }

    template<class T>
    std::vector<T> read(const T* src, int width) {
        std::vector<T> v(size_t(p.n_hits) * width);
        q.memcpy(v.data(), src, v.size() * sizeof(T)).wait_and_throw();
        return v;
    }

    static const uint8_t* bytes(const void* v) { return reinterpret_cast<const uint8_t*>(v); }

    // Production decode path: !use_slm_a, selectable use_rc4.
    void launch(bool fp16, bool use_rc4 = true) {
        check(dp::launch_dsv41_routed_moe_dpas_prepared(q, WT, bytes(gate), bytes(up), WT, bytes(down),
            nullptr, fp16 ? nullptr : y, nullptr, p, experts, FF, E, 10.0f, ws, ws.d_x_hf, false, use_rc4,
            fp16 ? yh : nullptr), "production launch");
    }

    struct Out { std::vector<hf> act; std::vector<float> y32; std::vector<hf> y16; };

    Out run(const std::vector<Hit>& hits, int m, bool dec) {
        ws.dec_ksplit = dec;
        ws.ksplit = false;
        plan(hits, m);
        Out o;
        for (int fp16 = 0; fp16 < 2; ++fp16) {
            q.memset(ws.d_act_hf, 0xff, 64 * FF * sizeof(hf));
            q.memset(y, 0xff, 64 * E * sizeof(float));
            q.memset(yh, 0xff, 64 * E * sizeof(hf));
            launch(fp16);
            if (!fp16) { o.act = read(ws.d_act_hf, FF); o.y32 = read(y, E); }
            else o.y16 = read(yh, E);
        }
        return o;
    }

    template<int R, int WK, bool Half>
    void dn_probe(int off, int count) {
        constexpr bool packed = iq1;
        constexpr int WN = 4;
        using K = DnKsplitProbe<WT, R, packed, WN, WK, Half>;
        const auto lut = packed ? ws.d_packed2b : ws.lut_for<WT>();
        d::InlineDnMeta12 inl = p.dn_inl;
        // Shift the inline table so the probe's group 0 is tile `off`.
        for (int u = 0; u < count; ++u) {
            inl.exp_cnt[u] = p.dn_inl.exp_cnt[off + u];
            for (int c = 0; c < 8; ++c) { inl.slot[u * 8 + c] = p.dn_inl.slot[(off + u) * 8 + c]; inl.wt[u * 8 + c] = p.dn_inl.wt[(off + u) * 8 + c]; }
        }
        q.parallel_for(sycl::nd_range<2>({size_t(count), size_t(E / 16 / WN) * K::THREADS}, {1, size_t(K::THREADS)}),
            K{down, ws.d_act_hf, lut, inl, y, yh, dw_dn, E, FF});
    }

    // WG_K=3 DownScale probe over the plan's RC2/RC4/RC8 buckets.
    template<int WK, bool Half>
    void dn_probe_all() {
        const int le2 = p.n_tiles_le2, le4 = std::max(le2, p.n_tiles_le4);
        if (le2) dn_probe<2, WK, Half>(0, le2);
        if (le4 > le2) dn_probe<4, WK, Half>(le2, le4 - le2);
        if (p.n_tiles > le4) dn_probe<8, WK, Half>(le4, p.n_tiles - le4);
    }

    // Production legacy DownScale (WG_K=1, WG_N=8, RC4/RC8 buckets, unpacked LUT).
    template<bool Half>
    void dn_legacy() {
        auto one = [&]<int R>(int off, int count) {
            using K = d::EsimdDsv41DownScaleDpasKernel<WT, R, false, false, 1, Half, 8>;
            q.parallel_for(sycl::nd_range<2>({size_t(count), size_t(E / 16)}, {1, 8}),
                K{down, ws.d_act_hf, ws.lut_for<WT>(), nullptr, nullptr, nullptr, nullptr, p.dn_inl,
                  Half ? nullptr : y, dw_dn, E, FF, off, p.stride(), Half ? yh : nullptr});
        };
        if (p.n_tiles_le4) one.template operator()<4>(0, p.n_tiles_le4);
        if (p.n_tiles > p.n_tiles_le4) one.template operator()<8>(p.n_tiles_le4, p.n_tiles - p.n_tiles_le4);
    }

    template<int WN>
    void gu_rc8_all() {
        // Every tile through RC8 at the given RC8 WG_N (rows independent of tile height).
        using K = d::EsimdDsv41GateUpDpasKernel<WT, false, 8, false, iq1, WN, 4>;
        const auto lut = iq1 ? ws.d_packed2b : ws.lut_for<WT>();
        q.parallel_for(sycl::nd_range<2>({size_t(p.n_tiles), size_t(FF / 16 / WN) * K::THREADS}, {1, size_t(K::THREADS)}),
            K{gate, up, ws.d_x_hf, lut, nullptr, nullptr, nullptr, nullptr, p.gu_inl,
              ws.d_act_hf, nullptr, dw, FF, E, 10.0f, 0, p.stride()});
    }

    void invariance() {
        // Token 0 owns slots 0..3 for every M (its hits come first).
        Out first;
        std::vector<hf> dn3_h0;
        std::vector<float> dn3_f0;
        for (int m = 1; m <= 8; ++m) {
            std::printf("INV %s M=%d\n", name, m);
            auto hits = inv_routes(m);
            // Run dec=false first so p and ws.d_act_hf retain the dec=true state for the probes below.
            Out off = run(hits, m, false);
            Out on = run(hits, m, true);
            cosine(off.act, on.act); cosine(off.y32, on.y32); cosine(off.y16, on.y16);
            if (m == 1) first = on;
            else {
                same(first.act.data(), on.act.data(), 4 * FF, "act M-invariance");
                same(first.y32.data(), on.y32.data(), 4 * E, "FP32 M-invariance");
                same(first.y16.data(), on.y16.data(), 4 * E, "FP16 M-invariance");
                invariant += 3;
            }
            // DownScale WG_K=3 probe on the dec_ksplit act (plan from run()).
            q.memset(y, 0xff, 64 * E * sizeof(float)); dn_probe_all<3, false>();
            auto f = read(y, E);
            q.memset(yh, 0xff, 64 * E * sizeof(hf)); dn_probe_all<3, true>();
            auto h = read(yh, E);
            cosine(on.y32, f); cosine(on.y16, h);
            if (m == 1) { dn3_f0 = f; dn3_h0 = h; }
            else {
                same(dn3_f0.data(), f.data(), 4 * E, "DN WK3 FP32 M-invariance");
                same(dn3_h0.data(), h.data(), 4 * E, "DN WK3 FP16 M-invariance");
                invariant += 2;
            }
            // Probe WG_K=1 vs production DownScale on dec=true act (both unpacked LUT for non-IQ1; packed for IQ1).
            q.memset(y, 0xff, 64 * E * sizeof(float)); dn_probe_all<1, false>();
            cosine(on.y32, read(y, E));
            // RC8 WN2 GateUp is 0-ULP with the dispatched WN4 buckets.
            q.memset(ws.d_act_hf, 0xff, 64 * FF * sizeof(hf)); gu_rc8_all<2>();
            same(on.act.data(), read(ws.d_act_hf, FF).data(), size_t(p.n_hits) * FF, "RC8 WN2 act");
            // Production moe_dpas_rc4_=false path (RC2 + RC8 without RC4) must match use_rc4=true bit for bit.
            q.memset(ws.d_act_hf, 0xff, 64 * FF * sizeof(hf));
            q.memset(y, 0xff, 64 * E * sizeof(float));
            launch(false, false);
            same(on.act.data(), read(ws.d_act_hf, FF).data(), size_t(p.n_hits) * FF, "dec use_rc4=false act");
            same(on.y32.data(), read(y, E).data(), size_t(p.n_hits) * E, "dec use_rc4=false y32");
        }
        // Non-inline metadata path (13 distinct single-hit tiles -> !use_inline) + M-invariance on token 0's hits.
        {
            static constexpr int shared[] = {3, 17, 40, 58};
            std::vector<Hit> noninl;
            for (int j = 0; j < 4; ++j) noninl.push_back({0, j, shared[j], 0.25f - 0.03125f * shared[j] / 64});
            for (int j = 0; j < 5; ++j) noninl.push_back({1, j, 4 + j, 0.1f + 0.01f * j});
            for (int j = 0; j < 4; ++j) noninl.push_back({2, j, 9 + j, 0.15f + 0.01f * j});
            ws.dec_ksplit = true; ws.ksplit = false;
            plan(noninl, 3, true);
            check(!p.use_inline && p.n_tiles == 13, "non-inline meta plan");
            q.memset(ws.d_act_hf, 0xff, 64 * FF * sizeof(hf));
            q.memset(y, 0xff, 64 * E * sizeof(float));
            launch(false, false);
            same(first.act.data(), read(ws.d_act_hf, FF).data(), 4 * FF, "non-inline act M-invariance");
            same(first.y32.data(), read(y, E).data(), 4 * E, "non-inline FP32 M-invariance");
        }
        // Legacy kill switch: dec_ksplit off + explicit ksplit stays the W20R path.
        ws.dec_ksplit = false; ws.ksplit = true;
        auto hits = inv_routes(1);
        plan(hits, 1);
        check(p.n_tiles_le2 == p.n_tiles, "legacy ksplit prefix");
        launch(true);
        ws.ksplit = false;
        std::printf("INVARIANCE %s M=1..8 act/FP32/FP16 + DN-WK3 0-ULP, cos>=0.99999 OK\n", name);
    }

    template<class A, class B>
    double abba(const char* op, int m, A a, B b) {
        auto time = [&](auto& run, int i) {
            plan(ep_routes(m, i), m);   // rotate routes; plan on host, uploaded inline
            q.memset(flush, i & 0xff, kFlush);   // evict L2: cold-DRAM weights
            q.wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            run();
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        };
        for (int i = 0; i < 2; ++i) { time(a, i); time(b, i); }
        constexpr int N = 24;
        std::array<double, N> x, yv;
        for (int i = 0; i < N; i += 2) {
            x[i] = time(a, i); yv[i] = time(b, i);
            yv[i + 1] = time(b, i + 1); x[i + 1] = time(a, i + 1);
        }
        auto median = [](auto& v) { std::sort(v.begin(), v.end()); return (v[N / 2 - 1] + v[N / 2]) / 2; };
        const double ua = median(x), ub = median(yv);
        std::printf("ABBA %s %s M=%d %.3f -> %.3f us %.4fx %s\n", name, op, m, ua, ub, ua / ub,
                    ua >= 1.05 * ub ? "win" : (ub >= 1.05 * ua ? "loss" : "flat"));
        return ua / ub;
    }

    void bench() {
        for (int m : {1, 2, 4, 6}) {
            for (bool fp16 : {true, false}) {
                abba(fp16 ? "E2E_FP16 dec0->dec1" : "E2E_FP32 dec0->dec1", m,
                     [&] { ws.dec_ksplit = false; launch(fp16); }, [&] { ws.dec_ksplit = true; launch(fp16); });
            }
            ws.dec_ksplit = true;
            abba("GU_RC8all WN4->WN2", m, [&] { gu_rc8_all<4>(); }, [&] { gu_rc8_all<2>(); });
            abba("DN_FP16 WK1->WK3", m, [&] { dn_legacy<true>(); }, [&] { dn_probe_all<3, true>(); });
            abba("DN_FP32 WK1->WK3", m, [&] { dn_legacy<false>(); }, [&] { dn_probe_all<3, false>(); });
        }
    }

    void go() {
        invariance();
        bench();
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
    const char* only = std::getenv("W20T_ONLY");
    auto run = [&]<uint32_t WT>() {
        if (only && std::string(only) != tname(WT)) { std::printf("SKIPPED %s (W20T_ONLY)\n", tname(WT)); return; }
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
    std::printf("GPU checks=%d failures=0 exact=%d M_invariance=%d memcmp=0 min_cos=%.9f cos_tests=%d\n",
                checks, exact, invariant, min_cos, cos_tests);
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
