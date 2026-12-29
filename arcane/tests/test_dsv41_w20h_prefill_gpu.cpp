// Wave-20H standalone CPU + ASan/UBSan + Card-5 GPU 0-ULP parity and microbenchmark gate.
// Covers H1 (MatmulF32SlmExactKernel), H2 (prepare + launch_prepared DPAS MoE meta),
// H3 (wo_a float4 deinterleave/interleave + Q8_0_P reuse_p), and H4 (Lossless Q8_0 M<=32 &
// global expert-grouped routed MoE out_slots).

#include "deepseek41_prefill_fast.hpp"

#ifdef TEST_GPU_MODE
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_dsv41_iquant_moe_dpas.hpp"
#include "xe2_q8p_dpas_m8.hpp"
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
#include <new>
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

void test_global_grouped_moe_cpu() {
    using namespace dsv41_fast;
    Dsv41GlobalGroupedPlan plan{};

    // Negative / invalid input guards.
    std::array<dsv41_ep::EpRankHit, 4> valid_hits{};
    valid_hits[0] = {0, 0, 0, 0.5f};
    req(!build_global_grouped_moe_plan(nullptr, 1, 4, 64, plan), "null hits rejected");
    req(!build_global_grouped_moe_plan(valid_hits.data(), 0, 4, 64, plan), "zero hits rejected");
    req(!build_global_grouped_moe_plan(valid_hits.data(), kMaxGlobalHits + 1, 256, 64, plan), "overflow hits rejected");
    req(!build_global_grouped_moe_plan(valid_hits.data(), 1, 4, 0, plan), "zero local experts rejected");
    req(!build_global_grouped_moe_plan(valid_hits.data(), 1, 4, kMaxGlobalLocalExperts + 1, plan),
        "excess local experts rejected");

    {
        auto bad = valid_hits;
        bad[0].local_expert = -1;
        req(!build_global_grouped_moe_plan(bad.data(), 1, 4, 64, plan), "negative expert rejected");
        bad[0].local_expert = 64;
        req(!build_global_grouped_moe_plan(bad.data(), 1, 4, 64, plan), "expert oob rejected");
        bad[0].local_expert = 0;
        bad[0].token_idx = -1;
        req(!build_global_grouped_moe_plan(bad.data(), 1, 4, 64, plan), "negative token rejected");
        bad[0].token_idx = 4;
        req(!build_global_grouped_moe_plan(bad.data(), 1, 4, 64, plan), "token oob rejected");
        bad[0].token_idx = 0;
        req(!build_global_grouped_moe_plan(bad.data(), 1, 65537, 64, plan), "M > uint16_t max rejected");
    }
    g_cpu_checks += 10;

    std::mt19937 rng(0x20a71ULL);
    auto verify_plan = [&](const std::vector<dsv41_ep::EpRankHit>& hits, int M, int n_exp) {
        req(build_global_grouped_moe_plan(hits.data(), int(hits.size()), M, n_exp, plan),
            "build_global_grouped_moe_plan failed");
        req(plan.total_hits == int(hits.size()), "total_hits mismatch");
        std::vector<int> seen(hits.size(), 0);
        int sum_hits = 0;
        for (int si = 0; si < plan.n_slices; ++si) {
            const auto& sl = plan.slices[size_t(si)];
            req(sl.n_hits >= 1 && sl.n_hits <= kSliceHitCap, "slice n_hits bounds");
            sum_hits += sl.n_hits;
#ifdef TEST_GPU_MODE
            const auto gp = make_grouped_hit_pack(sl.to_hit_pack(), sl.n_hits, true);
            req(gp.n_groups >= 1 && gp.n_groups <= sl.n_hits, "grouped n_groups bounds");
            std::array<int, 64> rem_per_exp{};
            for (int g = 0; g < gp.n_groups; ++g) {
                req(gp.group_len[g] >= 1 && gp.group_len[g] <= 4, "group_len bounds");
                if (gp.group_len[g] < 4) ++rem_per_exp[gp.local_expert[g]];
                req(rem_per_exp[gp.local_expert[g]] <= 1, "expert group split unnecessarily inside slice");
            }
#endif
            for (int k = 0; k < sl.n_hits; ++k) {
                const uint16_t orig = sl.out_slots[k];
                req(orig < hits.size(), "out_slot oob");
                ++seen[orig];
                req(sl.token_idx[k] == uint16_t(hits[orig].token_idx), "token_idx mismatch");
                req(sl.local_expert[k] == uint16_t(hits[orig].local_expert), "local_expert mismatch");
                req(std::bit_cast<uint32_t>(sl.weight[k]) == std::bit_cast<uint32_t>(hits[orig].weight),
                    "weight mismatch");
            }
        }
        req(sum_hits == int(hits.size()), "sum_hits mismatch");
        for (size_t j = 0; j < hits.size(); ++j) req(seen[j] == 1, "hit permutation not bijective");
        ++g_cpu_checks;
    };

    for (int nh : {1, 4, 36, 37, 256, 512, 1536}) {
        const int M = std::max(1, (nh + 5) / 6);
        // 1. All on one expert (max chunk splitting test).
        {
            std::vector<dsv41_ep::EpRankHit> h(static_cast<size_t>(nh), dsv41_ep::EpRankHit{});
            for (int j = 0; j < nh; ++j) h[size_t(j)] = {j % M, j % 6, 3, 0.125f * float((j % 7) + 1)};
            verify_plan(h, M, 64);
        }
        // 2. Pseudo-random skew across 64 experts.
        {
            std::vector<dsv41_ep::EpRankHit> h(static_cast<size_t>(nh), dsv41_ep::EpRankHit{});
            for (int j = 0; j < nh; ++j) {
                const int le = (rng() % 5 == 0) ? int(rng() % 4) : int(rng() % 64);
                h[size_t(j)] = {int(rng() % M), j % 6, le, -0.5f + float(rng() % 100) * 0.01f};
            }
            verify_plan(h, M, 64);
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

std::vector<float> rand_floats(std::mt19937& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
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
        if (wtype == GGML_IQ2_XXS || wtype == GGML_IQ1_S) {
            const uint16_t d = uint16_t(0x2800u + (rng() % 512u));
            std::memcpy(v.data() + off, &d, 2);
        } else if (wtype == GGML_Q2_K) {
            const uint16_t d = uint16_t(0x2800u + (rng() % 512u));
            const uint16_t dm = uint16_t(0x2800u + (rng() % 512u));
            std::memcpy(v.data() + off + 80u, &d, 2);
            std::memcpy(v.data() + off + 82u, &dm, 2);
        }
    }
    return v;
}

void check_finite(const std::vector<float>& v, const char* msg) {
    for (float x : v) req(std::isfinite(x), msg);
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

template <class Fn>
double bench_us(sycl::queue& q, Fn&& fn, int reps) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 5> v{};
    fn();
    q.wait_and_throw();
    for (int r = 0; r < 5; ++r) {
        const auto t0 = Clock::now();
        for (int i = 0; i < reps; ++i) fn();
        q.wait_and_throw();
        v[size_t(r)] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps;
    }
    std::sort(v.begin(), v.end());
    return v[2];
}

void test_h1_matmul_f32(sycl::queue& q, std::mt19937& rng) {
    constexpr int kMaxM = 256, kMaxN = 4096, kMaxK = 5120;
    GpuBuf<float> dw(q, rand_floats(rng, size_t(kMaxN) * kMaxK));
    GpuBuf<float> dx(q, rand_floats(rng, size_t(kMaxM) * kMaxK));
    GpuBuf<float> db(q, rand_floats(rng, kMaxN));
    GpuBuf<float> dy(q, size_t(kMaxM) * kMaxN);

    struct Shape { int N, K; };
    for (Shape sh : {Shape{384, 5120}, Shape{128, 512}, Shape{512, 5120}, Shape{32, 5120}, Shape{37, 512}}) {
        for (int M : {1, 4, 5, 6, 8, 9, 15, 16, 17, 31, 32, 33, 115, 255, 256}) {
            for (bool with_bias : {false, true}) {
                const float* bp = with_bias ? db.p : nullptr;
                q.memset(dy.p, 0xA5, size_t(M) * size_t(sh.N) * sizeof(float)).wait_and_throw();
                dsv41_attn::matmul_f32_f32acc(q, dw.p, dx.p, dy.p, M, sh.N, sh.K, bp, false);
                const auto ref = dy.read(size_t(M) * size_t(sh.N));
                q.memset(dy.p, 0x5A, size_t(M) * size_t(sh.N) * sizeof(float)).wait_and_throw();
                dsv41_attn::matmul_f32_f32acc(q, dw.p, dx.p, dy.p, M, sh.N, sh.K, bp, true);
                const auto got = dy.read(size_t(M) * size_t(sh.N));
                if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "H1 mismatch N=%d K=%d M=%d bias=%d\n", sh.N, sh.K, M, int(with_bias));
                    throw std::runtime_error("H1 0-ULP mismatch");
                }
                ++g_gpu_checks;
            }
        }
    }
    // Check N=4096 K=1280 (idx_q_b).
    for (int M : {5, 6, 17, 33, 256}) {
        dsv41_attn::matmul_f32_f32acc(q, dw.p, dx.p, dy.p, M, 4096, 1280, nullptr, false);
        const auto ref = dy.read(size_t(M) * 4096u);
        dsv41_attn::matmul_f32_f32acc(q, dw.p, dx.p, dy.p, M, 4096, 1280, nullptr, true);
        const auto got = dy.read(size_t(M) * 4096u);
        req(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0, "H1 idx_q_b mismatch");
        ++g_gpu_checks;
    }

    // ABBA microbenchmark on N=384,K=5120 (M=6, M=256) and N=4096,K=1280 (M=256).
    for (auto [M, N, K] : {std::tuple{6, 384, 5120}, {256, 384, 5120}, {256, 4096, 1280}}) {
        const int reps = (M <= 8) ? 20 : 6;
        const double off_us = bench_us(q, [&] {
            dsv41_attn::matmul_f32_f32acc(q, dw.p, dx.p, dy.p, M, N, K, nullptr, false);
        }, reps);
        const double on_us = bench_us(q, [&] {
            dsv41_attn::matmul_f32_f32acc(q, dw.p, dx.p, dy.p, M, N, K, nullptr, true);
        }, reps);
        std::printf("H1_BENCH M=%d N=%d K=%d legacy=%.2f us slm=%.2f us speedup=%.2fx\n",
                    M, N, K, off_us, on_us, off_us / on_us);
    }
}

void test_h2_prepared_moe_dpas(sycl::queue& q, DeviceContext& dev, std::mt19937& rng) {
    using namespace dsv41_moe_dpas;
    constexpr int kExp = 8, kE = 5120, kFF = 2304, kMaxM = 256, kMaxHits = 256;
    const size_t gu_exp_bytes = size_t(kE / 256) * ggml_block_bytes(GGML_IQ2_XXS) * kFF;
    const size_t dn_exp_bytes = size_t(kFF / 256) * ggml_block_bytes(GGML_IQ1_S) * kE;

    auto h_wg = init_finite_qbytes(rng, GGML_IQ2_XXS, kExp * gu_exp_bytes);
    auto h_wu = init_finite_qbytes(rng, GGML_IQ2_XXS, kExp * gu_exp_bytes);
    auto h_wd = init_finite_qbytes(rng, GGML_IQ1_S, kExp * dn_exp_bytes);
    GpuBuf<uint8_t> wg_raw(q, h_wg), wu_raw(q, h_wu), wd_raw(q, h_wd);
    GpuBuf<uint8_t> wg(q, h_wg), wu(q, h_wu), wd(q, h_wd);
    req(repack_dsv41_moe_to_xmx_gpu_inplace(q, GGML_IQ2_XXS, wg.p, kExp, kFF, kE), "repack wg");
    req(repack_dsv41_moe_to_xmx_gpu_inplace(q, GGML_IQ2_XXS, wu.p, kExp, kFF, kE), "repack wu");
    req(repack_dsv41_moe_to_xmx_gpu_inplace(q, GGML_IQ1_S, wd.p, kExp, kE, kFF), "repack wd");

    GpuBuf<float> dx(q, rand_floats(rng, size_t(kMaxM) * kE, -0.25f, 0.25f));
    GpuBuf<float> out_ref(q, size_t(kMaxHits) * kE);
    GpuBuf<float> out_got(q, size_t(kMaxHits) * kE);
    GpuBuf<float> out_scalar(q, size_t(kMaxHits) * kE);
    GpuBuf<float> fallback(q, size_t(kMaxHits) * kFF);

    Dsv41MoeDpasWorkspace ws{};
    (void)ws.allocate(&dev, kMaxM, kMaxHits, kE, kFF);
    PageAlignedBuffer<uint8_t> stage;
    stage.resize(128u << 10);

    for (int M : {1, 6, 64, 256}) {
        const int nh = M;
        std::vector<dsv41_ep::EpRankHit> hits(static_cast<size_t>(nh), dsv41_ep::EpRankHit{});
        for (int j = 0; j < nh; ++j) {
            hits[size_t(j)] = {j % M, j % 6, int(rng() % kExp), 0.1f + 0.05f * float(j % 5)};
        }
        q.memset(out_ref.p, 0, size_t(nh) * kE * sizeof(float)).wait_and_throw();
        q.memset(out_got.p, 0, size_t(nh) * kE * sizeof(float)).wait_and_throw();

        const bool d1 = launch_dsv41_routed_moe_dpas(
            q, GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p,
            dx.p, out_ref.p, fallback.p, hits.data(), nh, M, kExp, kFF, kE, 10.0f, ws, stage);
        req(d1, "H2 expected down_done=true");
        const auto plan = prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), nh, M, kExp, ws, stage);
        const bool d2 = launch_dsv41_routed_moe_dpas_prepared(
            q, GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p,
            dx.p, out_got.p, fallback.p, plan, kExp, kFF, kE, 10.0f, ws);
        req(d2, "H2 prepared expected down_done=true");

        const auto vref = out_ref.read(size_t(nh) * kE);
        const auto vgot = out_got.read(size_t(nh) * kE);
        check_finite(vref, "H2 non-finite ref");
        check_finite(vgot, "H2 non-finite got");
        req(std::memcmp(vref.data(), vgot.data(), vref.size() * sizeof(float)) == 0, "H2 prepared 0-ULP mismatch");
        ++g_gpu_checks;

        if (M == 6) {
            // Non-circular check vs scalar HitPack36 reference.
            Dsv41HitPack36 pack{};
            for (int j = 0; j < nh; ++j) {
                pack.token_idx[j] = uint16_t(hits[size_t(j)].token_idx);
                pack.local_expert[j] = uint16_t(hits[size_t(j)].local_expert);
                pack.weight[j] = hits[size_t(j)].weight;
            }
            launch_dsv41_routed_hits_gate_up_clamp(q, GGML_IQ2_XXS, wg_raw.p, gu_exp_bytes, wu_raw.p, gu_exp_bytes,
                                                   dx.p, fallback.p, pack, nh, M, kExp, kFF, kE, 10.0f, true, true);
            launch_dsv41_routed_hits_down_scale(q, GGML_IQ1_S, wd_raw.p, dn_exp_bytes, fallback.p, out_scalar.p,
                                                pack, nh, kExp, kE, kFF, true, true);
            const auto vsc = out_scalar.read(size_t(nh) * kE);
            check_finite(vsc, "H2 non-finite scalar ref");
            req(cosine_sim(vgot, vsc) > 0.999, "H2 DPAS vs scalar cosine mismatch");
            ++g_gpu_checks;
        }

        if (M == 256) {
            // 1. Re-preparing non-inline metadata invalidates prior non-inline plan.
            auto plan2 = prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), nh, M, kExp, ws, stage);
            (void)plan2;
            bool threw_stale = false;
            try {
                (void)launch_dsv41_routed_moe_dpas_prepared(
                    q, GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p,
                    dx.p, out_got.p, fallback.p, plan, kExp, kFF, kE, 10.0f, ws);
            } catch (const std::invalid_argument&) {
                threw_stale = true;
            }
            req(threw_stale, "H2 stale non-inline plan must throw");
            ++g_gpu_checks;

            // 2. Un-uploaded non-inline meta flag must throw.
            Dsv41MoEDpasPreparedPlan bad = plan2;
            bad.meta_uploaded = false;
            bool threw = false;
            try {
                (void)launch_dsv41_routed_moe_dpas_prepared(
                    q, GGML_IQ2_XXS, wg.p, wu.p, GGML_IQ1_S, wd.p,
                    dx.p, out_got.p, fallback.p, bad, kExp, kFF, kE, 10.0f, ws);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            req(threw, "H2 un-uploaded non-inline meta must throw");
            ++g_gpu_checks;
        }
    }
    // Check Q2_K fallback return=false + identical fallback_act_f32.
    {
        std::vector<dsv41_ep::EpRankHit> hits(64);
        for (int j = 0; j < 64; ++j) hits[size_t(j)] = {j, j % 6, j % kExp, 0.5f};
        GpuBuf<float> fb_ref(q, 64u * kFF);
        GpuBuf<float> fb_got(q, 64u * kFF);
        const bool r1 = launch_dsv41_routed_moe_dpas(
            q, GGML_IQ2_XXS, wg.p, wu.p, GGML_Q2_K, nullptr,
            dx.p, out_ref.p, fb_ref.p, hits.data(), 64, 64, kExp, kFF, kE, 10.0f, ws, stage);
        const auto plan = prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), 64, 64, kExp, ws, stage);
        const bool r2 = launch_dsv41_routed_moe_dpas_prepared(
            q, GGML_IQ2_XXS, wg.p, wu.p, GGML_Q2_K, nullptr,
            dx.p, out_got.p, fb_got.p, plan, kExp, kFF, kE, 10.0f, ws);
        req(!r1 && !r2, "H2 Q2_K fallback should return false");
        const auto a1 = fb_ref.read(64u * kFF);
        const auto a2 = fb_got.read(64u * kFF);
        req(std::memcmp(a1.data(), a2.data(), a1.size() * sizeof(float)) == 0, "H2 Q2_K fallback act mismatch");
        ++g_gpu_checks;
    }
}

void test_h3_wo_a_and_q8p_reuse(sycl::queue& q, std::mt19937& rng) {
    using namespace dsv41_attn;
    constexpr int kMaxM = 256, kN = 2304, kK = 5120, kOCat = kOGroups * kOLora;
    // Build valid Q8_0 wo_a [4096 -> 8192].
    const size_t q8_woa_bytes = size_t(kOCat) * ggml_row_bytes(GGML_Q8_0, kHeads * kHeadDim / kOGroups);
    std::vector<uint8_t> w_q8_host(q8_woa_bytes);
    for (size_t i = 0; i < w_q8_host.size(); ++i) {
        w_q8_host[i] = uint8_t(rng() & 0xFFu);
    }
    for (size_t b = 0; b < q8_woa_bytes; b += 34) {
        const uint16_t d = uint16_t(0x2800 + (rng() % 512));
        std::memcpy(w_q8_host.data() + b, &d, 2);
    }
    GpuBuf<uint8_t> d_wo_a(q, w_q8_host);
    GpuBuf<float> d_attn_in(q, rand_floats(rng, size_t(kMaxM) * kHeads * kHeadDim, -0.5f, 0.5f));
    GpuBuf<float> d_grp_in(q, size_t(kMaxM) * (kHeads * kHeadDim / kOGroups));
    GpuBuf<float> d_grp_out(q, size_t(kMaxM) * kOLora);
    GpuBuf<float> d_scratch_32k(q, size_t(kMaxM) * kHeads * kHeadDim);
    GpuBuf<float> d_attn_tmp(q, size_t(kMaxM) * kHeads * kHeadDim);
    GpuBuf<float> d_cat_ref(q, size_t(kMaxM) * kOCat);
    GpuBuf<float> d_cat_got(q, size_t(kMaxM) * kOCat);

    for (int M : {9, 16, 32, 33, 256}) {
        const size_t row_bytes = ggml_row_bytes(GGML_Q8_0, 4096);
        auto run_legacy = [&] {
            VerifyScope sc(true);
            for (int g = 0; g < kOGroups; ++g) {
                const uint8_t* wg = d_wo_a.p + size_t(g) * kOLora * row_bytes;
                extract_wo_a_group_in(q, d_attn_in.p, d_grp_in.p, M, g);
                for (int off = 0; off < M; off += kVerifyChunkMax) {
                    const int n = std::min(M - off, kVerifyChunkMax);
                    launch_gemm(q, GGML_Q8_0, wg, d_grp_in.p + size_t(off) * 4096u,
                                d_grp_out.p + size_t(off) * kOLora, kOLora, 4096, n,
                                nullptr, false, false, false, false, b70::kernel_plan::gemv_runtime_plan());
                }
                insert_wo_a_group_out(q, d_grp_out.p, d_cat_ref.p, M, g);
            }
        };
        auto run_fast = [&] {
            dsv41_fast::launch_dsv41_deinterleave_wo_a_in(q, d_attn_in.p, d_scratch_32k.p, M);
            for (int g = 0; g < kOGroups; ++g) {
                const uint8_t* wg = d_wo_a.p + size_t(g) * kOLora * row_bytes;
                const float* xp = d_scratch_32k.p + size_t(g) * size_t(M) * 4096u;
                float* yp = d_attn_tmp.p + size_t(g) * size_t(M) * kOLora;
                if (!dsv41_fast::launch_lossless_q8_0_m32_exact(q, GGML_Q8_0, wg, xp, yp, kOLora, 4096, M)) {
                    launch_gemm(q, GGML_Q8_0, wg, xp, yp, kOLora, 4096, M, nullptr, false, false, false, false);
                }
            }
            dsv41_fast::launch_dsv41_interleave_wo_a_out(q, d_attn_tmp.p, d_cat_got.p, M);
        };
        run_legacy();
        run_fast();
        const auto vref = d_cat_ref.read(size_t(M) * kOCat);
        const auto vgot = d_cat_got.read(size_t(M) * kOCat);
        req(std::memcmp(vref.data(), vgot.data(), vref.size() * sizeof(float)) == 0, "H3 wo_a 0-ULP mismatch");
        ++g_gpu_checks;

        if (M == 32 || M == 256) {
            const double t0 = bench_us(q, run_legacy, M == 32 ? 8 : 4);
            const double t1 = bench_us(q, run_fast, M == 32 ? 8 : 4);
            std::printf("H3_WOA_BENCH M=%d legacy=%.2f us fast=%.2f us speedup=%.2fx\n", M, t0, t1, t0 / t1);
        }
    }

    // Negative overlap check on deinterleave.
    bool threw_ov = false;
    try {
        dsv41_fast::launch_dsv41_deinterleave_wo_a_in(q, d_attn_in.p, d_attn_in.p, 4);
    } catch (const std::invalid_argument&) {
        threw_ov = true;
    }
    req(threw_ov, "H3 overlap must throw");
    ++g_gpu_checks;

    // Verify Q8_0_P reuse_p=true vs reuse_p=false at M={64, 128, 256}, N=2304, K=5120 with distinct dw1/dw2.
    const size_t nk = size_t(kN) * kK;
    auto make_q8p = [&] {
        std::vector<uint8_t> w(nk + nk / 16u);
        for (size_t i = 0; i < nk; ++i) w[i] = uint8_t(rng() & 0xFFu);
        for (size_t i = nk; i < w.size(); i += 2) {
            const uint16_t sc = uint16_t(0x1800 + (rng() % 1024));
            std::memcpy(w.data() + i, &sc, 2);
        }
        return w;
    };
    GpuBuf<uint8_t> dw1(q, make_q8p()), dw2(q, make_q8p());
    GpuBuf<float> dx_sh(q, rand_floats(rng, size_t(kMaxM) * kK, -0.5f, 0.5f));
    GpuBuf<float> dy1(q, size_t(kMaxM) * kN), dy2_ref(q, size_t(kMaxM) * kN), dy2_got(q, size_t(kMaxM) * kN);

    for (int M : {64, 128, 256}) {
        const size_t out_bytes = size_t(M) * kN * sizeof(float);
        q.memset(dy1.p, 0, out_bytes).wait_and_throw();
        q.memset(dy2_ref.p, 0, out_bytes).wait_and_throw();
        launch_gemm_normed_xmx(q, GGML_Q8_0_P, dw1.p, dx_sh.p, dy1.p, kN, kK, M, false, nullptr, false, true);
        launch_gemm_normed_xmx(q, GGML_Q8_0_P, dw2.p, dx_sh.p, dy2_ref.p, kN, kK, M, false, nullptr, false, true);

        q.memset(dy1.p, 0, out_bytes).wait_and_throw();
        q.memset(dy2_got.p, 0, out_bytes).wait_and_throw();
        launch_gemm_normed_xmx(q, GGML_Q8_0_P, dw1.p, dx_sh.p, dy1.p, kN, kK, M, false, nullptr, false, true);
        launch_gemm_normed_xmx(q, GGML_Q8_0_P, dw2.p, dx_sh.p, dy2_got.p, kN, kK, M, true, nullptr, false, true);
        const auto v1 = dy1.read(size_t(M) * kN);
        const auto vref = dy2_ref.read(size_t(M) * kN);
        const auto vgot = dy2_got.read(size_t(M) * kN);
        check_finite(vref, "H3 non-finite ref");
        check_finite(vgot, "H3 non-finite got");
        req(std::memcmp(vgot.data(), v1.data(), out_bytes) != 0, "H3 distinct dw1/dw2 must differ");
        req(std::memcmp(vref.data(), vgot.data(), out_bytes) == 0, "H3 reuse_p 0-ULP mismatch");
        ++g_gpu_checks;
    }
}

void test_h4_lossless_m32_and_global_hits(sycl::queue& q, DeviceContext& dev, std::mt19937& rng) {
    // Part A: Lossless Q8_0 M<=32 vs M=1 row-by-row.
    constexpr int kMaxM = 256, kMaxN = 5120, kMaxK = 5120;
    const size_t q8_bytes = size_t(kMaxN) * ggml_row_bytes(GGML_Q8_0, kMaxK);
    std::vector<uint8_t> w_q8(q8_bytes);
    for (size_t i = 0; i < w_q8.size(); ++i) w_q8[i] = uint8_t(rng() & 0xFFu);
    for (size_t b = 0; b < q8_bytes; b += 34) {
        const uint16_t d = uint16_t(0x2800 + (rng() % 512));
        std::memcpy(w_q8.data() + b, &d, 2);
    }
    GpuBuf<uint8_t> dw(q, w_q8);
    GpuBuf<float> dx(q, rand_floats(rng, size_t(kMaxM) * kMaxK, -0.5f, 0.5f));
    GpuBuf<float> dy_ref(q, size_t(kMaxM) * kMaxN), dy_got(q, size_t(kMaxM) * kMaxN);

    for (auto [N, K] : {std::pair{1280, 5120}, {512, 5120}, {1024, 4096}, {2304, 5120}, {5120, 2304}}) {
        for (int M : {9, 16, 31, 32, 33, 64, 127, 256}) {
            for (int r = 0; r < M; ++r) {
                launch_gemm(q, GGML_Q8_0, dw.p, dx.p + size_t(r) * K, dy_ref.p + size_t(r) * N, N, K, 1,
                            nullptr, false, false, false, false);
            }
            req(dsv41_fast::launch_lossless_q8_0_m32_exact(q, GGML_Q8_0, dw.p, dx.p, dy_got.p, N, K, M),
                "H4 m32 exact declined");
            const auto vref = dy_ref.read(size_t(M) * N);
            const auto vgot = dy_got.read(size_t(M) * N);
            req(std::memcmp(vref.data(), vgot.data(), vref.size() * sizeof(float)) == 0, "H4 Q8_0 m32 0-ULP mismatch");
            ++g_gpu_checks;
        }
    }
    // Benchmark M=256 VerifyScope(true) chunk=8 vs m32 on N=2304, K=5120.
    {
        const double t_chunk8 = bench_us(q, [&] {
            VerifyScope sc(true);
            for (int off = 0; off < 256; off += kVerifyChunkMax) {
                launch_gemm(q, GGML_Q8_0, dw.p, dx.p + size_t(off) * 5120u, dy_ref.p + size_t(off) * 2304u,
                            2304, 5120, kVerifyChunkMax, nullptr, false, false, false, false,
                            b70::kernel_plan::gemv_runtime_plan());
            }
        }, 4);
        const double t_m32 = bench_us(q, [&] {
            req(dsv41_fast::launch_lossless_q8_0_m32_exact(q, GGML_Q8_0, dw.p, dx.p, dy_got.p, 2304, 5120, 256),
                "bench m32");
        }, 4);
        std::printf("H4_Q8_M32_BENCH N=2304 K=5120 M=256 chunk8=%.2f us m32=%.2f us speedup=%.2fx\n",
                    t_chunk8, t_m32, t_chunk8 / t_m32);
    }

    // Part B: Global-grouped routed MoE out_slots vs token-order slicing (IQ2_XXS, IQ1_S, Q2_K).
    constexpr int kExp = 64, kE = 5120, kFF = 2304, kMaxHits = 512;
    GpuBuf<float> d_act_batch(q, size_t(kDsv41HitPackMax) * kFF);
    GpuBuf<float> d_out_ref(q, size_t(kMaxHits) * kE);
    GpuBuf<float> d_out_got(q, size_t(kMaxHits) * kE);
    (void)dev;

    for (uint32_t wtype : {GGML_IQ2_XXS, GGML_IQ1_S, GGML_Q2_K}) {
        const size_t rb_gu = dsv41_hits_detail::hits_row_bytes(wtype, kE);
        const size_t rb_dn = dsv41_hits_detail::hits_row_bytes(wtype, kFF);
        const size_t eb_gu = size_t(kFF) * rb_gu;
        const size_t eb_dn = size_t(kE) * rb_dn;
        GpuBuf<uint8_t> wg(q, init_finite_qbytes(rng, wtype, size_t(kExp) * eb_gu));
        GpuBuf<uint8_t> wu(q, init_finite_qbytes(rng, wtype, size_t(kExp) * eb_gu));
        GpuBuf<uint8_t> wd(q, init_finite_qbytes(rng, wtype, size_t(kExp) * eb_dn));

        for (int nh : {37, 256}) {
            const int M = 256;
            std::vector<dsv41_ep::EpRankHit> hits(static_cast<size_t>(nh), dsv41_ep::EpRankHit{});
            for (int j = 0; j < nh; ++j) {
                const int le = (rng() % 3 == 0) ? int(rng() % 6) : int(rng() % kExp);
                hits[size_t(j)] = {j % M, j % 6, le, 0.25f + 0.05f * float(j % 7)};
            }
            auto run_tok_order = [&] {
                for (int base = 0; base < nh; base += kDsv41HitPackMax) {
                    const int slice = std::min(nh - base, kDsv41HitPackMax);
                    Dsv41HitPack36 pack{};
                    for (int j = 0; j < slice; ++j) {
                        pack.token_idx[j] = uint16_t(hits[size_t(base + j)].token_idx);
                        pack.local_expert[j] = uint16_t(hits[size_t(base + j)].local_expert);
                        pack.weight[j] = hits[size_t(base + j)].weight;
                    }
                    launch_dsv41_routed_hits_gate_up_clamp(q, wtype, wg.p, eb_gu, wu.p, eb_gu, dx.p, d_act_batch.p,
                                                           pack, slice, M, kExp, kFF, kE, 10.0f, true, true);
                    launch_dsv41_routed_hits_down_scale(q, wtype, wd.p, eb_dn, d_act_batch.p,
                                                        d_out_ref.p + size_t(base) * kE, pack, slice, kExp, kE, kFF,
                                                        true, true);
                }
            };
            dsv41_fast::Dsv41GlobalGroupedPlan gplan{};
            req(dsv41_fast::build_global_grouped_moe_plan(hits.data(), nh, M, kExp, gplan), "H4 gplan failed");
            auto run_global_grouped = [&] {
                for (int si = 0; si < gplan.n_slices; ++si) {
                    const auto& sl = gplan.slices[size_t(si)];
                    const Dsv41HitPack36 pack = sl.to_hit_pack();
                    launch_dsv41_routed_hits_gate_up_clamp(q, wtype, wg.p, eb_gu, wu.p, eb_gu, dx.p, d_act_batch.p,
                                                           pack, sl.n_hits, M, kExp, kFF, kE, 10.0f, true, true);
                    launch_dsv41_routed_hits_down_scale(q, wtype, wd.p, eb_dn, d_act_batch.p, d_out_got.p, pack,
                                                        sl.n_hits, kExp, kE, kFF, true, true, sl.out_slots, nh);
                }
            };
            run_tok_order();
            run_global_grouped();
            const auto vref = d_out_ref.read(size_t(nh) * kE);
            const auto vgot = d_out_got.read(size_t(nh) * kE);
            req(std::memcmp(vref.data(), vgot.data(), vref.size() * sizeof(float)) == 0,
                "H4 global grouped MoE 0-ULP mismatch");
            ++g_gpu_checks;

            if (nh == 256 && wtype == GGML_IQ2_XXS) {
                const double t_tok = bench_us(q, run_tok_order, 2);
                const double t_grp = bench_us(q, run_global_grouped, 2);
                std::printf("H4_MOE_BENCH type=IQ2_XXS nh=256 tok_order=%.2f us global_grp=%.2f us speedup=%.2fx\n",
                            t_tok, t_grp, t_tok / t_grp);
            }
        }
        req(!dsv41_fast::launch_lossless_q8_0_m32_exact(q, GGML_Q8_0, dw.p + 1, dx.p, dy_got.p, 32, 32, 9),
            "H4 odd W must decline");
        req(!dsv41_fast::launch_lossless_q8_0_m32_exact(q, GGML_Q8_0, dw.p, dx.p, dx.p, 32, 32, 9),
            "H4 overlapping X/Y must decline");
        req(!dsv41_fast::launch_lossless_q8_0_m32_exact(q, GGML_Q8_0, dw.p, dx.p, dy_got.p, 1 << 24, 32, 9),
            "H4 oversized N must decline");
        g_gpu_checks += 3;
    }

    // Negative out_slots >= out_rows and duplicate out_slots checks.
    {
        Dsv41HitPack36 pack{};
        pack.local_expert[0] = 0;
        pack.weight[0] = 1.0f;
        uint16_t bad_slots[1] = {5};
        bool threw = false;
        const size_t eb_dn = size_t(kE) * dsv41_hits_detail::hits_row_bytes(GGML_Q2_K, kFF);
        GpuBuf<uint8_t> wd(q, eb_dn);
        try {
            launch_dsv41_routed_hits_down_scale(q, GGML_Q2_K, wd.p, eb_dn, d_act_batch.p, d_out_got.p,
                                                pack, 1, 1, kE, kFF, true, true, bad_slots, 4);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        req(threw, "H4 oob out_slot must throw");
        ++g_gpu_checks;

        uint16_t dup_slots[2] = {2, 2};
        bool threw_dup = false;
        try {
            launch_dsv41_routed_hits_down_scale(q, GGML_Q2_K, wd.p, eb_dn, d_act_batch.p, d_out_got.p,
                                                pack, 2, 1, kE, kFF, true, true, dup_slots, 4);
        } catch (const std::invalid_argument&) {
            threw_dup = true;
        }
        req(threw_dup, "H4 duplicate out_slot must throw");
        ++g_gpu_checks;
    }
}

void run_gpu_tests() {
    int card_idx = 0;
    if (const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR")) {
        if (const char* colon = std::strrchr(sel, ':')) card_idx = std::atoi(colon + 1);
    }
    DeviceContext dev(sycl::device{sycl::gpu_selector_v}, card_idx);
    std::printf("GPU device: %s\n", dev.dev.get_info<sycl::info::device::name>().c_str());
    std::mt19937 rng(0x20a72ULL);
    test_h1_matmul_f32(dev.q, rng);
    test_h2_prepared_moe_dpas(dev.q, dev, rng);
    test_h3_wo_a_and_q8p_reuse(dev.q, rng);
    test_h4_lossless_m32_and_global_hits(dev.q, dev, rng);
    std::printf("GPU checks=%d failures=0\n", g_gpu_checks);
}

#endif // TEST_GPU_MODE

} // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool want_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) want_gpu = true;
    }
    test_global_grouped_moe_cpu();
#ifdef TEST_GPU_MODE
    if (want_gpu) run_gpu_tests();
#else
    (void)want_gpu;
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
