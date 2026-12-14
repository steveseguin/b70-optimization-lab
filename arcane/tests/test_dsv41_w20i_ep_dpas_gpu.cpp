// Wave-20I standalone CPU + ASan/UBSan + Card-5 GPU 0-ULP parity and microbenchmark gate.
// Covers I1a (EP6 FP16 pull in exchange_moe_ep6_prepared), I1b (async DPAS metadata upload),
// I1c (SLM A-staging + [cnt<=4] RC=4 vs [cnt>4] RC=8 partition in xe2_dsv41_iquant_moe_dpas.hpp),
// and I2 (RopeLast64F32FastKernel token-level cos/sin hoisting in xe2_dsv41_attn.hpp).

#include "runtime/dsv41_ep.hpp"
#include "kernels/attention/xe2_dsv41_attn.hpp"

#ifdef TEST_GPU_MODE
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace b70;

int g_cpu_checks = 0;
#ifdef TEST_GPU_MODE
int g_gpu_checks = 0;
#endif

void req(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void test_cpu_invariants() {
    // 1. EP6 activation span bounds.
    {
        std::vector<dsv41_ep::EpRankHit> hits = {
            dsv41_ep::EpRankHit{5, 1, 9, 0.50f},
            dsv41_ep::EpRankHit{17, 0, 2, 0.25f},
            dsv41_ep::EpRankHit{42, 2, 1, 0.25f},
        };
        const auto s_on = dsv41_ep::ep6_activation_span(hits, 64, true);
        req(s_on.first == 5 && s_on.count == 38, "ep6_activation_span tight range mismatch");
        const auto s_off = dsv41_ep::ep6_activation_span(hits, 64, false);
        req(s_off.first == 0 && s_off.count == 64, "ep6_activation_span disabled mismatch");
        g_cpu_checks += 2;
    }

    // 2. Host combine oracle with signed-zero and cancellation.
    {
        constexpr int M = 2, D = 4;
        std::vector<float> slots(size_t(M) * dsv41_ep::kTopK * D, 0.0f);
        std::vector<float> shexp(size_t(M) * D, 0.0f);
        std::vector<float> out(size_t(M) * D, 0.0f);
        for (int k = 0; k < dsv41_ep::kTopK; ++k) slots[size_t(k) * D + 0] = -0.0f;
        slots[0 * D + 1] = 0x1p24f;
        slots[1 * D + 1] = 1.0f;
        slots[2 * D + 1] = -0x1p24f;
        shexp[0 * D + 0] = 0.0f;
        dsv41_ep::combine_ep6_slots_cpu(slots.data(), shexp.data(), out.data(), M, D);
        req(!std::signbit(out[0]) && out[0] == 0.0f, "combine signed zero mismatch");
        req(out[1] == 0.0f, "combine ordered fold mismatch");
        g_cpu_checks += 2;
    }

    // 3. RoPE host resolver stability across ratios.
    {
        for (int ratio : {0, 1, 2}) {
            const auto r = dsv41_attn::detail::resolve_rope(ratio);
            req(std::isfinite(r.theta_step) && std::isfinite(r.magnitude) && r.magnitude > 0.0f,
                "resolve_rope non-finite");
            const float a = r.angle(131072, 31);
            req(std::isfinite(a), "resolve_rope angle non-finite");
            ++g_cpu_checks;
        }
    }

    std::printf("CPU checks=%d failures=0\n", g_cpu_checks);
}

#ifdef TEST_GPU_MODE

template <class T>
struct GpuBuf {
    sycl::queue& q;
    T* p = nullptr;
    size_t count = 0;

    GpuBuf(sycl::queue& queue, size_t n)
        : q(queue), p(sycl::aligned_alloc_device<T>(64, std::max<size_t>(1, n), q)), count(n) {
        if (!p) throw std::bad_alloc();
    }
    GpuBuf(sycl::queue& queue, const std::vector<T>& v) : GpuBuf(queue, v.size()) {
        if (!v.empty()) q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    ~GpuBuf() {
        try { q.wait(); } catch (...) {}
        if (p) sycl::free(p, q);
    }
    std::vector<T> read(size_t n) const {
        std::vector<T> out(n);
        if (n) q.memcpy(out.data(), p, n * sizeof(T)).wait_and_throw();
        return out;
    }
};

std::vector<float> rand_floats(std::mt19937& rng, size_t n, float lo = -0.35f, float hi = 0.35f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

std::vector<uint8_t> init_finite_qbytes(std::mt19937& rng, uint32_t wtype, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    for (size_t i = 0; i < bytes; ++i) v[i] = uint8_t(rng() & 0xFFu);
    const size_t blk = ggml_block_bytes(wtype);
    for (size_t off = 0; off + blk <= bytes; off += blk) {
        if (wtype == GGML_IQ1_M) {
            // IQ1_M stores 4 high nibbles of fp16 scale d in the top nibble of uint16_t scales[0..3] (bytes 48..55).
            for (int k = 0; k < 4; ++k) {
                v[off + 48u + size_t(k) * 2u + 1u] = uint8_t((v[off + 48u + size_t(k) * 2u + 1u] & 0x0Fu) | 0x20u);
            }
        } else if (wtype == GGML_Q2_K) {
            const uint16_t d = uint16_t(0x2800u + (rng() % 512u));
            const uint16_t dm = uint16_t(0x2800u + (rng() % 512u));
            std::memcpy(v.data() + off + 80u, &d, 2);
            std::memcpy(v.data() + off + 82u, &dm, 2);
        } else {
            const uint16_t d = uint16_t(0x2800u + (rng() % 512u));
            std::memcpy(v.data() + off, &d, 2);
        }
    }
    return v;
}

void check_finite(const std::vector<float>& v, const char* msg) {
    for (float x : v) {
        if (!std::isfinite(x)) throw std::runtime_error(msg);
    }
}

template <class Fn>
double bench_us(sycl::queue& q, Fn&& fn, int reps = 5) {
    fn();
    q.wait_and_throw();
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        q.wait_and_throw();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (us < best) best = us;
    }
    return best;
}

std::vector<dsv41_ep::EpRankHit> make_hits(std::mt19937& rng, int M, int nh, int n_exp, int min_tok = 0) {
    const int span = std::max(1, M - min_tok);
    std::vector<dsv41_ep::EpRankHit> hits(static_cast<size_t>(nh), dsv41_ep::EpRankHit{});
    for (int j = 0; j < nh; ++j) {
        const int tok = min_tok + (j % span);
        const int le = (j % 3 == 0) ? (j % std::min(4, n_exp)) : int(rng() % n_exp);
        hits[size_t(j)] = {tok, j % dsv41_ep::kTopK, le, 0.1f + 0.03f * float(j % 7)};
    }
    return hits;
}

void test_i1bc_dpas_all_types(sycl::queue& q, DeviceContext& dev, std::mt19937& rng) {
    using namespace dsv41_moe_dpas;
    constexpr int kExp = 64, kE = 5120, kFF = 2304, kMaxM = 256, kMaxHits = 1536;
    GpuBuf<float> dx(q, rand_floats(rng, size_t(kMaxM) * kE, -0.25f, 0.25f));
    GpuBuf<sycl::half> dx_hf(q, size_t(kMaxM) * kE);
    GpuBuf<float> out_ref(q, size_t(kMaxHits) * kE);
    GpuBuf<float> out_got(q, size_t(kMaxHits) * kE);
    GpuBuf<float> fallback_ref(q, size_t(kMaxHits) * kFF);
    GpuBuf<float> fallback_got(q, size_t(kMaxHits) * kFF);

    Dsv41MoeDpasWorkspace ws{};
    (void)ws.allocate(&dev, kMaxM, kMaxHits, kE, kFF);
    PageAlignedBuffer<uint8_t> stage;
    stage.resize(128u << 10);

    // Check all 7 DPAS types (covering gate/up and down) + Q2_K down fallback.
    const std::array<std::pair<uint32_t, uint32_t>, 8> type_pairs = {{
        {GGML_IQ2_XXS, GGML_IQ1_S},
        {GGML_IQ1_S,   GGML_IQ2_XXS},
        {GGML_IQ2_S,   GGML_IQ2_XS},
        {GGML_IQ2_XS,  GGML_IQ2_S},
        {GGML_IQ1_M,   GGML_IQ3_XXS},
        {GGML_IQ3_S,   GGML_IQ3_S},
        {GGML_IQ3_XXS, GGML_IQ1_M},
        {GGML_IQ2_XXS, GGML_Q2_K},
    }};

    for (auto [gu_t, dn_t] : type_pairs) {
        const size_t gu_exp_bytes = size_t(kE / 256) * ggml_block_bytes(gu_t) * kFF;
        GpuBuf<uint8_t> wg(q, init_finite_qbytes(rng, gu_t, kExp * gu_exp_bytes));
        GpuBuf<uint8_t> wu(q, init_finite_qbytes(rng, gu_t, kExp * gu_exp_bytes));
        req(repack_dsv41_moe_to_xmx_gpu_inplace(q, gu_t, wg.p, kExp, kFF, kE), "repack wg");
        req(repack_dsv41_moe_to_xmx_gpu_inplace(q, gu_t, wu.p, kExp, kFF, kE), "repack wu");

        std::optional<GpuBuf<uint8_t>> wd;
        const bool expect_dn = is_dsv41_dpas_type(dn_t);
        if (expect_dn) {
            const size_t dn_exp_bytes = size_t(kFF / 256) * ggml_block_bytes(dn_t) * kE;
            wd.emplace(q, init_finite_qbytes(rng, dn_t, kExp * dn_exp_bytes));
            req(repack_dsv41_moe_to_xmx_gpu_inplace(q, dn_t, wd->p, kExp, kE, kFF), "repack wd");
        }
        const uint8_t* wd_p = wd ? wd->p : nullptr;

        // Exercise inline (nh=6, nh=18), sparse span (min_tok=37 inside M=256), and uploaded mixed-count (nh=250, 1536).
        struct Case { int M; int nh; int min_tok; };
        const std::array<Case, 4> cases = {{
            {1,   6,    0},
            {6,   18,   0},
            {256, 40,   37},
            {256, 1536, 0},
        }};
        for (const Case& cs : cases) {
            const auto hits = make_hits(rng, cs.M, cs.nh, kExp, cs.min_tok);
            // Reference: legacy path (use_slm_a=false, use_rc4=false, async_upload=false).
            const auto plan_sync = prepare_dsv41_routed_moe_dpas_meta(
                q, hits.data(), cs.nh, cs.M, kExp, ws, stage, false);
            req(plan_sync.n_tiles >= 1 && plan_sync.n_tiles_le4 >= 0 &&
                plan_sync.n_tiles_le4 <= plan_sync.n_tiles, "plan partition bounds");
            q.memset(out_ref.p, 0, size_t(cs.nh) * kE * sizeof(float)).wait_and_throw();
            q.memset(fallback_ref.p, 0, size_t(cs.nh) * kFF * sizeof(float)).wait_and_throw();
            const bool d_ref = launch_dsv41_routed_moe_dpas_prepared(
                q, gu_t, wg.p, wu.p, dn_t, wd_p, dx.p, out_ref.p, fallback_ref.p,
                plan_sync, kExp, kFF, kE, 10.0f, ws, nullptr, false, false);
            req(d_ref == expect_dn, "ref down_done mismatch");
            const auto vref = expect_dn ? out_ref.read(size_t(cs.nh) * kE) : fallback_ref.read(size_t(cs.nh) * kFF);
            check_finite(vref, "W20I ref non-finite");

            for (auto [slm_a, rc4, use_prepacked, use_async] : {
                    std::tuple{true,  false, false, false},
                    std::tuple{false, true,  false, false},
                    std::tuple{true,  true,  false, false},
                    std::tuple{true,  true,  true,  true}}) {
                const auto plan = prepare_dsv41_routed_moe_dpas_meta(
                    q, hits.data(), cs.nh, cs.M, kExp, ws, stage, use_async);
                const sycl::half* pre_p = nullptr;
                if (use_prepacked) {
                    const size_t span_off = size_t(plan.min_tok) * kE;
                    const size_t span_elems = size_t(plan.max_tok - plan.min_tok + 1) * kE;
                    launch_dsv41_pack_x_half(q, dx.p + span_off, dx_hf.p + span_off, span_elems);
                    pre_p = dx_hf.p;
                }
                q.memset(out_got.p, 0, size_t(cs.nh) * kE * sizeof(float)).wait_and_throw();
                q.memset(fallback_got.p, 0, size_t(cs.nh) * kFF * sizeof(float)).wait_and_throw();
                const bool d_got = launch_dsv41_routed_moe_dpas_prepared(
                    q, gu_t, wg.p, wu.p, dn_t, wd_p, use_prepacked ? nullptr : dx.p,
                    out_got.p, fallback_got.p, plan, kExp, kFF, kE, 10.0f, ws,
                    pre_p, slm_a, rc4);
                req(d_got == expect_dn, "got down_done mismatch");
                const auto vgot = expect_dn ? out_got.read(size_t(cs.nh) * kE)
                                            : fallback_got.read(size_t(cs.nh) * kFF);
                check_finite(vgot, "W20I got non-finite");
                req(std::memcmp(vref.data(), vgot.data(), vref.size() * sizeof(float)) == 0,
                    "W20I I1c/I1b 0-ULP mismatch");
                ++g_gpu_checks;
            }
        }

        if ((gu_t == GGML_IQ2_XXS && dn_t == GGML_IQ1_S) ||
            (gu_t == GGML_IQ2_S   && dn_t == GGML_IQ2_XS) ||
            (gu_t == GGML_IQ3_XXS && dn_t == GGML_IQ1_M)) {
            const char* name = (gu_t == GGML_IQ2_XXS) ? "IQ2_XXS+IQ1_S"
                             : (gu_t == GGML_IQ2_S)   ? "IQ2_S+IQ2_XS"
                                                      : "IQ3_XXS+IQ1_M";
            for (auto [bm, bnh, lbl] : {
                    std::tuple{6,   18,   "M=6_sparse"},
                    std::tuple{6,   36,   "M=6_dense"},
                    std::tuple{32,  192,  "M=32"},
                    std::tuple{256, 1536, "M=256"}}) {
                const auto bhits = make_hits(rng, bm, bnh, kExp, 0);
                const auto bplan = prepare_dsv41_routed_moe_dpas_meta(q, bhits.data(), bnh, bm, kExp, ws, stage, false);
                const int reps = (bm <= 32) ? 15 : 4;
                const double t_leg = bench_us(q, [&] {
                    launch_dsv41_routed_moe_dpas_prepared(
                        q, gu_t, wg.p, wu.p, dn_t, wd_p, dx.p, out_ref.p, fallback_ref.p,
                        bplan, kExp, kFF, kE, 10.0f, ws, nullptr, false, false);
                }, reps);
                const double t_rc4_only = bench_us(q, [&] {
                    launch_dsv41_routed_moe_dpas_prepared(
                        q, gu_t, wg.p, wu.p, dn_t, wd_p, dx.p, out_got.p, fallback_got.p,
                        bplan, kExp, kFF, kE, 10.0f, ws, nullptr, false, true);
                }, reps);
                const double t_slm = bench_us(q, [&] {
                    launch_dsv41_routed_moe_dpas_prepared(
                        q, gu_t, wg.p, wu.p, dn_t, wd_p, dx.p, out_got.p, fallback_got.p,
                        bplan, kExp, kFF, kE, 10.0f, ws, nullptr, true, false);
                }, reps);
                const double t_slm_rc4 = bench_us(q, [&] {
                    launch_dsv41_routed_moe_dpas_prepared(
                        q, gu_t, wg.p, wu.p, dn_t, wd_p, dx.p, out_got.p, fallback_got.p,
                        bplan, kExp, kFF, kE, 10.0f, ws, nullptr, true, true);
                }, reps);
                const double t_pre = bench_us(q, [&] {
                    launch_dsv41_routed_moe_dpas_prepared(
                        q, gu_t, wg.p, wu.p, dn_t, wd_p, dx.p, out_got.p, fallback_got.p,
                        bplan, kExp, kFF, kE, 10.0f, ws, dx_hf.p, true, false);
                }, reps);
                std::printf("I1C_BENCH %s %s tiles=%d(le4=%d) leg=%.1f us rc4=%.1f (%.2fx) slm=%.1f (%.2fx) slm+rc4=%.1f (%.2fx) slm+pre=%.1f (%.2fx)\n",
                            name, lbl, bplan.n_tiles, bplan.n_tiles_le4,
                            t_leg, t_rc4_only, t_leg / t_rc4_only,
                            t_slm, t_leg / t_slm,
                            t_slm_rc4, t_leg / t_slm_rc4,
                            t_pre, t_leg / t_pre);
            }
        }
    }

    // Negative guards: n_tiles_le4 out of range, unaligned prepacked_x_hf, overlapping out vs prepacked_x_hf.
    {
        const auto hits = make_hits(rng, 4, 12, kExp, 0);
        auto bad_plan = prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), 12, 4, kExp, ws, stage, false);
        const size_t gu_eb = size_t(kE / 256) * ggml_block_bytes(GGML_IQ2_XXS) * kFF;
        const size_t dn_eb = size_t(kFF / 256) * ggml_block_bytes(GGML_IQ1_S) * kE;
        GpuBuf<uint8_t> wg(q, gu_eb), wu(q, gu_eb), wd(q, dn_eb);

        for (int bad_le4 : {-1, bad_plan.n_tiles + 1}) {
            auto p = bad_plan;
            p.n_tiles_le4 = bad_le4;
            bool threw = false;
            try {
                launch_dsv41_routed_moe_dpas_prepared(
                    q, GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p, dx.p, out_got.p, fallback_got.p,
                    p, 1, kFF, kE, 10.0f, ws);
            } catch (const std::invalid_argument&) { threw = true; }
            req(threw, "invalid n_tiles_le4 must throw");
            ++g_gpu_checks;
        }
        {
            bool threw_align = false;
            try {
                launch_dsv41_routed_moe_dpas_prepared(
                    q, GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p, nullptr, out_got.p, fallback_got.p,
                    bad_plan, 1, kFF, kE, 10.0f, ws, dx_hf.p + 1, true, true);
            } catch (const std::invalid_argument&) { threw_align = true; }
            req(threw_align, "unaligned prepacked_x_hf must throw");
            ++g_gpu_checks;
        }
        {
            bool threw_ov = false;
            try {
                launch_dsv41_routed_moe_dpas_prepared(
                    q, GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p, nullptr, out_got.p, fallback_got.p,
                    bad_plan, 1, kFF, kE, 10.0f, ws, reinterpret_cast<const sycl::half*>(out_got.p), true, true);
            } catch (const std::invalid_argument&) { threw_ov = true; }
            req(threw_ov, "overlapping prepacked_x_hf/out must throw");
            ++g_gpu_checks;
        }
        {
            bool threw_act_ov = false;
            try {
                launch_dsv41_routed_moe_dpas_prepared(
                    q, GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p, nullptr, out_got.p, fallback_got.p,
                    bad_plan, 1, kFF, kE, 10.0f, ws, ws.d_act_hf, true, true);
            } catch (const std::invalid_argument&) { threw_act_ov = true; }
            req(threw_act_ov, "overlapping prepacked_x_hf/ws.d_act_hf must throw");
            ++g_gpu_checks;
        }
        {
            bool threw_pack_ov = false;
            try {
                launch_dsv41_pack_x_half(q, dx.p, reinterpret_cast<sycl::half*>(dx.p), size_t(4) * kE);
            } catch (const std::invalid_argument&) { threw_pack_ov = true; }
            req(threw_pack_ov, "overlapping launch_dsv41_pack_x_half must throw");
            ++g_gpu_checks;
        }

        // Non-circular esx::fma Down-pass 0-ULP check against unmodified iq12_moe_dpas::eval_iq12_tile (wt=1.0f).
        {
            const std::vector<dsv41_ep::EpRankHit> ref_hits = {
                {0, 0, 0, 1.0f},
                {1, 1, 0, 1.0f},
                {2, 2, 0, 1.0f},
            };
            const auto h_wd_f = init_finite_qbytes(rng, GGML_IQ1_S, dn_eb);
            GpuBuf<uint8_t> wd_f(q, h_wd_f);
            req(repack_dsv41_moe_to_xmx_gpu_inplace(q, GGML_IQ1_S, wd_f.p, 1, kE, kFF), "repack non-circ wd");
            const auto h_act = rand_floats(rng, size_t(3) * kFF, -0.5f, 0.5f);
            std::vector<sycl::half> h_act_hf(size_t(3) * kFF);
            for (size_t i = 0; i < h_act.size(); ++i) h_act_hf[i] = sycl::half(h_act[i]);
            GpuBuf<sycl::half> d_act_hf(q, h_act_hf);

            const std::array<int32_t, 1> u_nu = {1};
            const std::array<int32_t, 1> u_exp = {0};
            const std::array<int32_t, 1> u_cnt = {3};
            const std::array<int32_t, 8> u_slot = {0, 1, 2, 0, 0, 0, 0, 0};
            GpuBuf<int32_t> d_nu(q, std::vector<int32_t>(u_nu.begin(), u_nu.end()));
            GpuBuf<int32_t> d_exp(q, std::vector<int32_t>(u_exp.begin(), u_exp.end()));
            GpuBuf<int32_t> d_cnt(q, std::vector<int32_t>(u_cnt.begin(), u_cnt.end()));
            GpuBuf<int32_t> d_slot(q, std::vector<int32_t>(u_slot.begin(), u_slot.end()));

            const uint32_t* lut_dn = ws.lut_for<GGML_IQ1_S>();
            const size_t exp_dw_dn = dn_eb / sizeof(uint32_t);
            const size_t groups = size_t(kE / 16) / 8u;
            q.memset(out_ref.p, 0, size_t(3) * kE * sizeof(float)).wait_and_throw();
            q.memset(out_got.p, 0, size_t(3) * kE * sizeof(float)).wait_and_throw();

            q.parallel_for(
                sycl::nd_range<2>({1u, groups * 8u}, {1u, 8u}),
                iq12_moe_dpas::EsimdMoeDownIq12DpasKernel<GGML_IQ1_S, false>{
                    reinterpret_cast<const uint32_t*>(wd_f.p), d_act_hf.p, lut_dn,
                    d_nu.p, d_exp.p, d_cnt.p, d_slot.p, out_ref.p, exp_dw_dn, kE, kFF});
            b70::dsv41_moe_dpas::detail::InlineDnMeta12 dn_inl{};
            dn_inl.exp_cnt[0] = (0u) | (3u << 16u);
            for (int c = 0; c < 3; ++c) {
                dn_inl.slot[c] = uint16_t(c);
                dn_inl.wt[c] = 1.0f;
            }
            q.parallel_for(
                sycl::nd_range<2>({1u, groups * 8u}, {1u, 8u}),
                b70::dsv41_moe_dpas::detail::EsimdDsv41DownScaleDpasKernel<GGML_IQ1_S, 4, true>{
                    reinterpret_cast<const uint32_t*>(wd_f.p), d_act_hf.p, lut_dn,
                    nullptr, nullptr, nullptr, nullptr, dn_inl, out_got.p, exp_dw_dn, kE, kFF, 0});
            const auto vref_nc = out_ref.read(size_t(3) * kE);
            const auto vgot_nc = out_got.read(size_t(3) * kE);
            check_finite(vref_nc, "non-circ IQ1_S ref non-finite");
            req(std::memcmp(vref_nc.data(), vgot_nc.data(), vref_nc.size() * sizeof(float)) == 0,
                "non-circ EsimdMoeDownIq12DpasKernel vs EsimdDsv41DownScaleDpasKernel<RC=4,SLM_A=true> 0-ULP mismatch");
            (void)ref_hits;
            ++g_gpu_checks;
        }
    }
}

void test_i1a_ep_fp16_pull(DeviceContext& dev, std::mt19937& rng) {
    using namespace dsv41_ep;
    using namespace dsv41_moe_dpas;
    constexpr int kExp = 64, kE = kEmbd, kFF = 2304, kMaxM = 256, kMaxHits = 1536;

    std::vector<sycl::queue> extra_qs;
    extra_qs.reserve(kEpRanks - 1);
    std::array<sycl::queue*, kEpRanks> qs{};
    qs[0] = &dev.q;
    for (int r = 1; r < kEpRanks; ++r) {
        extra_qs.emplace_back(dev.ctx, dev.dev, sycl::property::queue::in_order{});
        qs[r] = &extra_qs.back();
    }

    const size_t gu_eb = size_t(kE / 256) * ggml_block_bytes(GGML_IQ2_XXS) * kFF;
    const size_t dn_eb = size_t(kFF / 256) * ggml_block_bytes(GGML_IQ1_S) * kE;
    GpuBuf<uint8_t> wg(dev.q, init_finite_qbytes(rng, GGML_IQ2_XXS, kExp * gu_eb));
    GpuBuf<uint8_t> wu(dev.q, init_finite_qbytes(rng, GGML_IQ2_XXS, kExp * gu_eb));
    GpuBuf<uint8_t> wd(dev.q, init_finite_qbytes(rng, GGML_IQ1_S, kExp * dn_eb));
    req(repack_dsv41_moe_to_xmx_gpu_inplace(dev.q, GGML_IQ2_XXS, wg.p, kExp, kFF, kE), "ep repack wg");
    req(repack_dsv41_moe_to_xmx_gpu_inplace(dev.q, GGML_IQ2_XXS, wu.p, kExp, kFF, kE), "ep repack wu");
    req(repack_dsv41_moe_to_xmx_gpu_inplace(dev.q, GGML_IQ1_S, wd.p, kExp, kE, kFF), "ep repack wd");

    std::array<Dsv41MoeDpasWorkspace, kEpRanks> wss{};
    std::array<PageAlignedBuffer<uint8_t>, kEpRanks> stages{};
    for (int r = 0; r < kEpRanks; ++r) {
        (void)wss[r].allocate(&dev, kMaxM, kMaxHits, kE, kFF);
        stages[r].resize(128u << 10);
    }

    GpuBuf<float> dx(dev.q, rand_floats(rng, size_t(kMaxM) * kE, -0.25f, 0.25f));
    GpuBuf<float> dsh(dev.q, rand_floats(rng, size_t(kMaxM) * kE, -0.25f, 0.25f));
    GpuBuf<float> dout_ref(dev.q, size_t(kMaxM) * kE), dout_got(dev.q, size_t(kMaxM) * kE);

    for (EpP2pMode p2p_mode : {EpP2pMode::On, EpP2pMode::Off}) {
        Dsv41Ep6Comm comm(qs, kMaxM, 1, 1, p2p_mode, false);
        for (int M : {1, 6, 64, 256}) {
            const int owner = M % kEpRanks;
            std::vector<int32_t> ids(size_t(M) * kTopK);
            std::vector<float> weights(size_t(M) * kTopK);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < kTopK; ++k) {
                    ids[size_t(m) * kTopK + k] = int32_t(((m * 13 + k * 67) % kTotalExperts));
                    weights[size_t(m) * kTopK + k] = 0.1f + 0.02f * float(k);
                }
            }

            std::array<std::optional<Dsv41MoEDpasPreparedPlan>, kEpRanks> plans{};
            auto prepare_fn = [&](int rank, const EpRankHit* hits, int nh) {
                plans[size_t(rank)].reset();
                if (nh <= 0) return;
                plans[size_t(rank)] = prepare_dsv41_routed_moe_dpas_meta(
                    *qs[rank], hits, nh, M, kExp, wss[rank], stages[rank], true);
            };
            auto run_fn = [&](int rank, const EpRankHit*, int, const float* x, float* out,
                              const sycl::half* x_hf) {
                req(plans[size_t(rank)].has_value(), "ep missing prepared plan");
                req(launch_dsv41_routed_moe_dpas_prepared(
                        *qs[rank], GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p,
                        x, out, nullptr, *plans[size_t(rank)], kExp, kFF, kE, 10.0f,
                        wss[rank], x_hf, true, true),
                    "ep dpas down expected");
            };

            comm.exchange_moe_ep6_prepared(
                owner, M, dx.p, ids.data(), weights.data(), run_fn, dsh.p, dout_ref.p,
                []() {}, prepare_fn, nullptr, false);
            const float* g_ref = comm.last_gather_dev(owner);
            std::vector<float> gather_r(size_t(M) * kTopK * kE);
            qs[owner]->memcpy(gather_r.data(), g_ref, gather_r.size() * sizeof(float)).wait_and_throw();
            const auto out_r = dout_ref.read(size_t(M) * kE);

            comm.exchange_moe_ep6_prepared(
                owner, M, dx.p, ids.data(), weights.data(), run_fn, dsh.p, dout_got.p,
                []() {}, prepare_fn, nullptr, true);
            const float* g_got = comm.last_gather_dev(owner);
            std::vector<float> gather_g(size_t(M) * kTopK * kE);
            qs[owner]->memcpy(gather_g.data(), g_got, gather_g.size() * sizeof(float)).wait_and_throw();
            const auto out_g = dout_got.read(size_t(M) * kE);

            check_finite(out_r, "I1a non-finite ref");
            check_finite(out_g, "I1a non-finite got");
            req(std::memcmp(gather_r.data(), gather_g.data(), gather_r.size() * sizeof(float)) == 0,
                "I1a EP6 fp16_x_pull gather 0-ULP mismatch");
            req(std::memcmp(out_r.data(), out_g.data(), out_r.size() * sizeof(float)) == 0,
                "I1a EP6 fp16_x_pull combine 0-ULP mismatch");
            ++g_gpu_checks;
        }
    }
    for (auto* qp : qs) qp->wait_and_throw();
}

void test_i2_rope_hoist(sycl::queue& q, std::mt19937& rng) {
    using namespace dsv41_attn;
    constexpr int kMaxM = 256, kMaxH = 64, kMaxD = 576;
    const auto x_host = rand_floats(rng, size_t(kMaxM) * kMaxH * kMaxD, -1.0f, 1.0f);
    GpuBuf<float> dx_ref(q, x_host), dx_got(q, x_host);
    std::vector<int32_t> pos_host(kMaxM);
    for (int m = 0; m < kMaxM; ++m) pos_host[m] = (m * 509) % 131072;
    GpuBuf<int32_t> d_pos(q, pos_host);

    for (int ratio : {0, 1, 2}) {
        for (bool fwd : {true, false}) {
            for (auto [M, nh, hd] : {
                    std::tuple{1, 1, 512},
                    std::tuple{1, 32, 128},
                    std::tuple{6, 64, 512},
                    std::tuple{128, 32, 128},
                    std::tuple{256, 64, 512}}) {
                const size_t n_el = size_t(M) * nh * hd;
                for (bool use_dev_pos : {false, true}) {
                    q.memcpy(dx_ref.p, x_host.data(), n_el * sizeof(float)).wait_and_throw();
                    q.memcpy(dx_got.p, x_host.data(), n_el * sizeof(float)).wait_and_throw();
                    const int32_t* pdev = use_dev_pos ? d_pos.p : nullptr;
                    rope_last64_inplace_f32(q, dx_ref.p, 1023, pdev, M, nh, hd, ratio, fwd, false);
                    rope_last64_inplace_f32(q, dx_got.p, 1023, pdev, M, nh, hd, ratio, fwd, true);
                    const auto vref = dx_ref.read(n_el);
                    const auto vgot = dx_got.read(n_el);
                    check_finite(vgot, "I2 RoPE non-finite");
                    req(std::memcmp(vref.data(), vgot.data(), n_el * sizeof(float)) == 0,
                        "I2 RoPE 0-ULP mismatch");
                    ++g_gpu_checks;
                }
            }
        }
    }

    for (auto [M, nh, hd] : {
            std::tuple{1, 64, 512},
            std::tuple{6, 64, 512},
            std::tuple{128, 32, 128},
            std::tuple{256, 32, 128},
            std::tuple{256, 64, 512}}) {
        const int reps = (M <= 6) ? 40 : 12;
        const double t_leg = bench_us(q, [&] {
            rope_last64_inplace_f32(q, dx_ref.p, 1024, nullptr, M, nh, hd, 1, true, false);
        }, reps);
        const double t_fst = bench_us(q, [&] {
            rope_last64_inplace_f32(q, dx_got.p, 1024, nullptr, M, nh, hd, 1, true, true);
        }, reps);
        std::printf("I2_ROPE_BENCH M=%d H=%d D=%d legacy=%.2f us hoist=%.2f us speedup=%.2fx\n",
                    M, nh, hd, t_leg, t_fst, t_leg / t_fst);
    }
}

void run_gpu_tests() {
    int card_idx = 0;
    if (const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR")) {
        if (const char* colon = std::strrchr(sel, ':')) card_idx = std::atoi(colon + 1);
    }
    DeviceContext dev(sycl::device{sycl::gpu_selector_v}, card_idx);
    std::printf("GPU device: %s\n", dev.dev.get_info<sycl::info::device::name>().c_str());
    std::mt19937 rng(0x20190u);

    test_i1bc_dpas_all_types(dev.q, dev, rng);
    test_i1a_ep_fp16_pull(dev, rng);
    test_i2_rope_hoist(dev.q, rng);

    std::printf("GPU checks=%d failures=0\n", g_gpu_checks);
}

#endif

} // namespace

int main(int argc, char** argv) {
    try {
        bool want_gpu = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--gpu") want_gpu = true;
        }
        test_cpu_invariants();
#ifdef TEST_GPU_MODE
        if (want_gpu) run_gpu_tests();
#else
        (void)want_gpu;
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-20I FAIL: %s\n", e.what());
        return 1;
    }
}
