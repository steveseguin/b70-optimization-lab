// Wave-24O (#543): host policy/tree/KS checks and Card-5 GPU verification for
// native 16-row (--spec 1..15) Muse Glimmer 1.5 DFlash-2, 16-node DDTree,
// Split-K sub-batching inside the 8 MiB workspace, forward in-place KV/tap
// compaction, and 2-M-tile Dpas*2M ESIMD kernels.
#define B70_MUSE_DDTREE_STANDALONE
#include "muse_glimmer_tree.hpp"
#include "muse_glimmer_dflash.hpp"
#include "../src/models/xe2_q4k_muse_vnni_dpas.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace host_test {
using namespace b70::muse;
using namespace b70::muse::df2;
namespace vnni = b70::q4k_muse_vnni;

static int checks = 0;
#define HCHECK(ok) do { if (!(ok)) throw std::runtime_error( \
    std::string("HOST FAIL line ") + std::to_string(__LINE__) + ": " #ok); ++checks; } while (false)

template<class Ex = std::invalid_argument, class Fn>
static void rejects(Fn fn) {
    try { fn(); } catch (const Ex&) { ++checks; return; }
    throw std::runtime_error("Expected exception was not thrown");
}

static void check_meta_and_paths(const DdTreePlan& plan) {
    const TreeDeviceMeta meta = tree_device_meta(plan);
    constexpr int kv_pos = 100;
    for (int m = 0; m < plan.n; ++m) {
        HCHECK(meta.node_depth(m) == plan.depth[m]);
        const uint64_t anc = meta.ancestors(m);
        uint16_t mask = 0;
        for (int d = 0; d <= plan.depth[m]; ++d) {
            HCHECK(TreeDeviceMeta::physical(anc, kv_pos, kv_pos + d) == size_t(kv_pos + plan.anc_row[m][d]));
            mask |= uint16_t(1u << plan.anc_row[m][d]);
        }
        HCHECK(plan.anc_mask[m] == mask);
        HCHECK(TreeDeviceMeta::physical(anc, kv_pos, kv_pos - 1) == size_t(kv_pos - 1));
        int path_buf[max_rows]{};
        for (int d = 0; d <= plan.depth[m]; ++d) path_buf[d] = plan.anc_row[m][d];
        const TreePathRows pr = tree_path_rows(path_buf, plan.depth[m] + 1);
        for (int d = 0; d <= plan.depth[m]; ++d) HCHECK(pr.at(d) == path_buf[d]);
        // In-place forward compaction safety: path.at(j) >= j strictly for every j >= 1.
        for (int d = 1; d <= plan.depth[m]; ++d) HCHECK(pr.at(d) >= d);
    }
}

static void test_policy_16() {
    static_assert(kPolicyMaxRows == 16 && max_rows == 16 && proposals == 15);
    static_assert(sizeof(TreeDeviceMeta) == 136 && sizeof(TreePathRows) == 16);
    static_assert(sizeof(DdTreePlan::anc_mask[0]) == 4);
    for (int k = 1; k <= 15; ++k) {
        auto p = resolve_spec_policy(1, true, true, k, nullptr, nullptr, true, true);
        HCHECK(p.start == k && p.lo == k && p.hi == k && !p.adaptive);
        HCHECK(parse_ddtree_nodes(std::to_string(k).c_str()) == k);
    }
    auto p_def = resolve_spec_policy(1, true, false, 3, nullptr, nullptr, true, true);
    HCHECK(p_def.start == 6 && p_def.lo == 3 && p_def.hi == 15 && p_def.adaptive);
    auto p_spd = resolve_spec_policy(2, true, false, 3, nullptr, nullptr, true, true);
    HCHECK(p_spd.start == 15 && p_spd.lo == 15 && p_spd.hi == 15 && !p_spd.adaptive);
    auto p_wide = resolve_spec_policy(1, true, false, 3, nullptr, "12,4,15", true, true);
    HCHECK(p_wide.start == 12 && p_wide.lo == 4 && p_wide.hi == 15 && p_wide.adaptive);
    rejects([] { resolve_spec_policy(1, true, true, 16, nullptr, nullptr, true, true); });
    rejects([] { parse_bal_spec("16"); });
    rejects([] { parse_bal_spec("12,4,16"); });
    rejects([] { parse_ddtree_nodes("16"); });
    rejects([] { parse_ddtree_nodes("0"); });
}

static void test_trees_16() {
    int32_t ids[proposals * topk];
    float scores[proposals * topk * topk]{};
    for (int i = 0; i < proposals * topk; ++i) ids[i] = 100 + i;

    // 1. Wide fan-out tree (16 nodes: root + 15 depth-1 siblings).
    {
        const auto plan = build_ddtree_from_lattice(77, 15, ids, scores, 15, 1.f, 0.02f);
        HCHECK(plan.n == 16 && plan.is_tree);
        check_meta_and_paths(plan);
        HCHECK((plan.anc_mask[15] & (1u << 15)) != 0);
        HCHECK((plan.anc_mask[15] & (1u << 0)) != 0);
    }
    // 2. Full 16-node linear chain (depth 0..15) — tests bits 8..15 of anc_mask & nibble packing.
    {
        std::fill_n(scores, proposals * topk * topk, -10.f);
        for (int d = 0; d < proposals; ++d) scores[(d * topk + d) * topk + d + 1] = 20.f;
        const auto plan = build_ddtree_from_lattice(42, 15, ids, scores, 15, 1.f, 0.0f);
        HCHECK(plan.n == 16 && !plan.is_tree);
        check_meta_and_paths(plan);
        HCHECK(plan.anc_mask[15] == 0xFFFFu);
        int32_t preds[max_rows]{}, emitted[max_rows]{};
        int rows[max_rows]{};
        for (int i = 0; i < 15; ++i) preds[i] = plan.tokens[i + 1];
        preds[15] = 9999;
        const int keep = accept_ddtree(plan, preds, nullptr, emitted, rows);
        HCHECK(keep == 15 && emitted[15] == 9999 && is_identity_prefix(rows, 16));
    }
    // 3. Asymmetric 16-node branching tree with late backtrack & stop check.
    {
        DdTreePlan plan{};
        plan.n = 16;
        // Branch A: 0->1->2->3->4->5->6->7->8 (depth 8), Branch B: 3->9->10->11, Branch C: 1->12->13->14->15
        const int8_t par[16] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 3, 9, 10, 1, 12, 13, 14};
        for (int i = 0; i < 16; ++i) { plan.parent[i] = par[i]; plan.tokens[i] = 500 + i; }
        finalize_tree_plan(plan);
        HCHECK(plan.is_tree && plan.depth[8] == 8 && plan.depth[11] == 6 && plan.depth[15] == 5);
        check_meta_and_paths(plan);
        int32_t preds[max_rows]{}, emitted[max_rows]{};
        int rows[max_rows]{};
        // Follow Branch C: 0->1->12->13->14->15 then emit 777
        preds[0] = 501; preds[1] = 512; preds[12] = 513; preds[13] = 514; preds[14] = 515; preds[15] = 777;
        const int keep = accept_ddtree(plan, preds, nullptr, emitted, rows);
        HCHECK(keep == 5 && emitted[5] == 777);
        const int want[6] = {0, 1, 12, 13, 14, 15};
        for (int i = 0; i <= keep; ++i) HCHECK(rows[i] == want[i]);
    }
    // 4. TreePathRows rejects out-of-range / non-increasing rows.
    int bad0[2] = {1, 2};
    rejects([&] { tree_path_rows(bad0, 2); });
    int bad1[3] = {0, 5, 5};
    rejects([&] { tree_path_rows(bad1, 3); });
    int wide_ok[2] = {0, 16};
    HCHECK(tree_path_rows(wide_ok, 2).at(1) == 16);
    int bad2[2] = {0, 32};
    rejects([&] { tree_path_rows(bad2, 2); });
}

static void test_ks_16() {
    for (int m = 1; m <= 16; ++m) {
        const size_t cap = vnni::max_partials_for_m(m);
        const int n4[4] = {4096, 256, 256, 4096};
        const int ksp = vnni::select_project_ks(m, 6656, 19968);
        HCHECK(ksp == 1 || (ksp >= 2 && size_t(ksp) * m * 6656 <= cap));
        const int ks4 = vnni::select_project4_ks(m, n4, 6656);
        HCHECK(ks4 == 1 || (ks4 >= 2 && size_t(ks4) * m * vnni::project4_width(n4) <= cap));
        const int ksg = vnni::select_gate_up_ks(m, 19968, 6656);
        HCHECK(ksg == 1 || (ksg >= 2 && size_t(2) * ksg * m * 19968 <= cap));
        const int ksfc = vnni::select_project_ks(m, 6656, 33280);
        HCHECK(ksfc == 1 || (ksfc >= 2 && size_t(ksfc) * m * 6656 <= cap));
        const int ksh = vnni::select_project_ks(m, 202048, 6656);
        HCHECK(ksh == 1);
    }
    const int n4_tp1[4] = {4096, 256, 256, 4096};
    HCHECK(vnni::select_project_ks(16, 6656, 19968) == 4);
    HCHECK(vnni::select_project4_ks(16, n4_tp1, 6656) == 4);
    HCHECK(vnni::choose_ks(1, 17, 256, 256) == 0);
    // Split-K 1x B70 sub-batch math: 32 * 32 * 130 = 133,120 floats/row -> max_sub_m = 15 (16 splits into 15 + 1).
    const size_t cap = 2097152;
    const size_t per_row = size_t(32) * 32 * 130;
    HCHECK(cap / per_row == 15);
}

static int run() {
    test_policy_16();
    test_trees_16();
    test_ks_16();
    std::printf("MUSE_W24O_HOST_PASS checks=%d sizeof_meta=%zu sizeof_path=%zu\n",
                checks, sizeof(TreeDeviceMeta), sizeof(TreePathRows));
    return 0;
}
} // namespace host_test

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>

namespace gpu_test {
using namespace b70;
using namespace b70::muse;
namespace df = b70::muse::df2;
namespace vnni = b70::q4k_muse_vnni;
using bf16 = sycl::ext::oneapi::bfloat16;

struct Mem {
    sycl::queue& q;
    std::vector<void*> ptrs;
    explicit Mem(sycl::queue& q_) : q(q_) {}
    ~Mem() { q.wait(); for (void* p : ptrs) sycl::free(p, q); }
    template<class T> T* dev(size_t n) {
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::bad_alloc();
        ptrs.push_back(p);
        return p;
    }
    template<class T> T* up(const std::vector<T>& v) {
        T* p = dev<T>(v.size());
        q.copy(v.data(), p, v.size()).wait_and_throw();
        return p;
    }
    template<class T> std::vector<T> dn(const T* p, size_t n) {
        std::vector<T> v(n);
        q.copy(p, v.data(), n).wait_and_throw();
        return v;
    }
};

static uint16_t f32_to_f16_bits(float f) {
    sycl::half h(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

static void put32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }

static std::vector<uint8_t> make_raw_q4k(int n, int k, std::mt19937& rng) {
    const int blocks = k / 256;
    std::vector<uint8_t> raw(size_t(n) * blocks * 144, 0);
    std::uniform_real_distribution<float> sd(0.01f, 0.04f), md(0.0f, 0.02f);
    std::uniform_int_distribution<int> qb(0, 255);
    for (int r = 0; r < n; ++r) for (int b = 0; b < blocks; ++b) {
        uint8_t* blk = raw.data() + (size_t(r) * blocks + b) * 144;
        const uint16_t db = f32_to_f16_bits(sd(rng)), mb = f32_to_f16_bits(md(rng));
        put32(blk, uint32_t(db) | (uint32_t(mb) << 16));
        put32(blk + 4, 0x01010101u);
        put32(blk + 8, 0x01010101u);
        put32(blk + 12, 0x11111111u);
        for (int j = 16; j < 144; ++j) blk[j] = uint8_t(qb(rng));
    }
    return raw;
}

static std::vector<vnni::PackedUniformQ4KTile16x256> pack_raw(const std::vector<uint8_t>& raw, int n, int k) {
    std::vector<vnni::PackedUniformQ4KTile16x256> pk(size_t(n / 16) * (k / 256));
    if (!vnni::pack_uniform_q4k_rows_to_vnni(raw.data(), n, k, reinterpret_cast<uint8_t*>(pk.data())))
        throw std::runtime_error("pack failed");
    return pk;
}

static std::vector<float> ref_gemm(const uint8_t* raw, const float* x, int m, int n, int k, int planes) {
    const int blocks = k / 256;
    std::vector<float> y(size_t(m) * n, 0.f);
    for (int row = 0; row < m; ++row) for (int col = 0; col < n; ++col) {
        double acc = 0.0;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = raw + (size_t(col) * blocks + b) * 144;
            uint32_t h[4];
            std::memcpy(h, blk, 16);
            const float d = f16_bits_to_f32(uint16_t(h[0]));
            const float nmin = -f16_bits_to_f32(uint16_t(h[0] >> 16)) * float(h[2] & 63u);
            for (int e = 0; e < 256; ++e) {
                const float v = x[size_t(row) * k + b * 256 + e];
                const bf16 hi(v);
                const float qv = float(hi) + (planes == 2 ? float(bf16(v - float(hi))) : 0.f);
                acc += (double(d) * vnni::raw_nibble(blk, e) + double(nmin)) * double(qv);
            }
        }
        y[size_t(row) * n + col] = float(acc);
    }
    return y;
}

static void check_close(const std::vector<float>& got, const std::vector<float>& ref,
                        double max_abs, double max_rel, const char* tag) {
    double worst_abs = 0.0, worst_rel = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = std::abs(double(got[i]) - double(ref[i]));
        worst_abs = std::max(worst_abs, diff);
        worst_rel = std::max(worst_rel, diff / std::max(1.0, double(std::abs(ref[i]))));
    }
    if (!std::isfinite(worst_abs) || worst_abs > max_abs || worst_rel > max_rel)
        throw std::runtime_error(std::string(tag) + " worst_abs=" + std::to_string(worst_abs) +
                                 " worst_rel=" + std::to_string(worst_rel));
}

static void check_exact(const void* a, const void* b, size_t bytes, const char* tag) {
    if (std::memcmp(a, b, bytes))
        throw std::runtime_error(std::string(tag) + " bitwise mismatch");
}

static void test_dpas_2m(sycl::queue& q) {
    Mem mem(q);
    std::mt19937 rng(2415);
    std::uniform_real_distribution<float> xd(-1.f, 1.f);
    constexpr int K = 1024, N = 256;
    const int n4[4] = {128, 64, 64, 128};
    auto raw0 = make_raw_q4k(N, K, rng), raw1 = make_raw_q4k(N, K, rng);
    auto pk0 = pack_raw(raw0, N, K), pk1 = pack_raw(raw1, N, K);
    uint8_t* w0 = reinterpret_cast<uint8_t*>(mem.up(pk0));
    uint8_t* w1 = reinterpret_cast<uint8_t*>(mem.up(pk1));

    std::vector<std::vector<uint8_t>> raw4(4);
    const uint8_t* w4[4];
    for (int j = 0; j < 4; ++j) {
        raw4[j] = make_raw_q4k(n4[j], K, rng);
        auto pkj = pack_raw(raw4[j], n4[j], K);
        w4[j] = reinterpret_cast<uint8_t*>(mem.up(pkj));
    }

    auto* p = mem.dev<bf16>(32 * K);
    auto* sx = mem.dev<float>(16 * (K / 256));
    auto* partials = mem.dev<float>(vnni::kMaxPartialsFloats2M);
    auto* y = mem.dev<float>(16 * N);
    auto* y_ref = mem.dev<float>(16 * N);
    float* y4[4];
    for (int j = 0; j < 4; ++j) y4[j] = mem.dev<float>(16 * n4[j]);

    for (int m : {9, 12, 13, 15, 16}) {
        std::vector<float> xh(size_t(m) * K);
        for (float& v : xh) v = xd(rng);
        float* x = mem.up(xh);

        // 1. SIMT 0-ULP vs M=1 serial oracle.
        vnni::simt_project(q, w0, x, y, N, K, m);
        for (int r = 0; r < m; ++r)
            vnni::simt_project(q, w0, x + size_t(r) * K, y_ref + size_t(r) * N, N, K, 1);
        q.wait_and_throw();
        check_exact(mem.dn(y, size_t(m) * N).data(), mem.dn(y_ref, size_t(m) * N).data(),
                    size_t(m) * N * sizeof(float), "simt_project 2M 0-ULP");

        vnni::simt_gate_up_swiglu(q, w0, w1, x, y, N, K, m);
        for (int r = 0; r < m; ++r)
            vnni::simt_gate_up_swiglu(q, w0, w1, x + size_t(r) * K, y_ref + size_t(r) * N, N, K, 1);
        q.wait_and_throw();
        check_exact(mem.dn(y, size_t(m) * N).data(), mem.dn(y_ref, size_t(m) * N).data(),
                    size_t(m) * N * sizeof(float), "simt_gate_up 2M 0-ULP");

        // 2. DPAS 2M (1-plane & 2-plane, KS=1,2,4) vs exact BF16-plane reference.
        for (int planes : {1, 2}) {
            const auto rg = ref_gemm(raw0.data(), xh.data(), m, N, K, planes);
            const auto ru = ref_gemm(raw1.data(), xh.data(), m, N, K, planes);
            std::vector<float> rgu(size_t(m) * N);
            for (size_t i = 0; i < rgu.size(); ++i)
                rgu[i] = (rg[i] / (1.f + std::exp(-rg[i]))) * ru[i];
            for (int ks : {1, 2, 4}) {
                const double tol_abs = planes == 2 ? 5e-4 : 1e-3;
                vnni::dpas_project(q, w0, x, p, sx, partials, y, N, K, m, planes, ks, false, false);
                q.wait_and_throw();
                check_close(mem.dn(y, size_t(m) * N), rg, tol_abs, 1e-4, "dpas_project_2m");
                vnni::dpas_gate_up_swiglu(q, w0, w1, x, p, sx, partials, y, N, K, m, planes, ks, false, false);
                q.wait_and_throw();
                check_close(mem.dn(y, size_t(m) * N), rgu, tol_abs * 2.0, 2e-4, "dpas_gate_up_2m");
                vnni::dpas_project4(q, w4, x, p, sx, partials, y4, n4, K, m, planes, ks, false, false);
                q.wait_and_throw();
                for (int j = 0; j < 4; ++j)
                    check_close(mem.dn(y4[j], size_t(m) * n4[j]),
                                ref_gemm(raw4[j].data(), xh.data(), m, n4[j], K, planes), tol_abs, 1e-4, "dpas_project4_2m");
            }
        }
    }

    // 3. Card-5 microbench: DpasProject2M vs 2 x DpasProject(8) on real Muse FFN shape (19968 x 6656, M=16).
    constexpr int BM = 16, BN = 6656, BK = 19968;
    auto rawb = make_raw_q4k(BN, BK, rng);
    auto pkb = pack_raw(rawb, BN, BK);
    uint8_t* wb = reinterpret_cast<uint8_t*>(mem.up(pkb));
    std::vector<float> xb_h(size_t(BM) * BK);
    for (float& v : xb_h) v = xd(rng);
    float* xb = mem.up(xb_h);
    auto* pb = mem.dev<bf16>(32 * BK);
    auto* sxb = mem.dev<float>(16 * (BK / 256));
    auto* yb = mem.dev<float>(size_t(BM) * BN);
    const int ks16 = vnni::select_project_ks(16, BN, BK);
    const int ks8 = vnni::select_project_ks(8, BN, BK);
    auto timed = [&](int planes, bool two_m) {
        auto run = [&] {
            if (two_m)
                vnni::dpas_project(q, wb, xb, pb, sxb, partials, yb, BN, BK, 16, planes, ks16, false, true);
            else {
                vnni::dpas_project(q, wb, xb, pb, sxb, partials, yb, BN, BK, 8, planes, ks8, false, true);
                vnni::dpas_project(q, wb, xb + size_t(8) * BK, pb, sxb, partials, yb + size_t(8) * BN,
                                   BN, BK, 8, planes, ks8, false, true);
            }
        };
        for (int i = 0; i < 3; ++i) run();
        q.wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 12; ++i) run();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 12.0;
    };
    for (int planes : {2, 1}) {
        const double a1 = timed(planes, true), b1 = timed(planes, false);
        const double b2 = timed(planes, false), a2 = timed(planes, true);
        const double us2m = 0.5 * (a1 + a2), us_split = 0.5 * (b1 + b2);
        std::printf("W24O_BENCH_DPAS2M planes=%d shape=16x6656x19968 ks16=%d ks8=%d 2m_us=%.1f split8_us=%.1f speedup=%.2fx\n",
                    planes, ks16, ks8, us2m, us_split, us_split / us2m);
        if (us_split / us2m < 1.15)
            throw std::runtime_error("DpasProject2M speedup below 1.15x");
    }
    std::fflush(stdout);
}

static void test_tree_16_gpu(sycl::queue& q) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    Mem mem(q);
    std::mt19937 rng(9916);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    df::DdTreePlan plan{};
    plan.n = 16;
    const int8_t par[16] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 3, 9, 10, 1, 12, 13, 14};
    for (int i = 0; i < 16; ++i) { plan.parent[i] = par[i]; plan.tokens[i] = 10 + i; }
    df::finalize_tree_plan(plan);
    const TreeDeviceMeta meta = tree_device_meta(plan);

    // 1. Sub-batched Split-K (1x B70 n_heads=32, kv_pos=4096 -> splits=32 -> 15+1 sub-batches inside 8 MiB!)
    //    plus straddling short/long SWA wrap (kv_pos=125).
    for (int kv_pos : {125, 2046, 4096}) {
        const int n_heads = 32, n_kv_heads = 2, D = 128, M = 16, window = kv_pos == 2046 ? 2048 : 0;
        const int total_rows = kv_pos + M;
        std::vector<float> q_h(size_t(M) * n_heads * D);
        std::vector<sycl::half> kf_h(size_t(total_rows) * n_kv_heads * D), vf_h(kf_h.size());
        std::vector<int8_t> kq_h(kf_h.size()), vq_h(kf_h.size());
        std::vector<sycl::half> ks_h(kf_h.size() / 32), vs_h(kf_h.size() / 32);
        for (float& v : q_h) v = dist(rng);
        for (size_t i = 0; i < kf_h.size(); ++i) {
            kf_h[i] = sycl::half(dist(rng));
            vf_h[i] = sycl::half(dist(rng));
            kq_h[i] = int8_t((int(i * 13 + kv_pos) % 251) - 125);
            vq_h[i] = int8_t((int(i * 7 + kv_pos) % 251) - 125);
        }
        for (size_t i = 0; i < ks_h.size(); ++i) {
            ks_h[i] = sycl::half(0.01f + 0.001f * float(i % 17));
            vs_h[i] = sycl::half(0.01f + 0.001f * float(i % 13));
        }
        float* q_d = mem.up(q_h);
        auto* kf = mem.up(kf_h), *vf = mem.up(vf_h);
        auto* kq = mem.up(kq_h), *vq = mem.up(vq_h);
        auto* ks = mem.up(ks_h), *vs = mem.up(vs_h);
        float* out_tree = mem.dev<float>(q_h.size());
        float* out_ref = mem.dev<float>(q_h.size());
        const float scale = 1.f / std::sqrt(float(D));

        for (bool q8 : {false, true}) {
            if (q8) launch_muse_gqa_tree<true>(q, splitk_ws, q_d, kf, vf, kq, ks, vq, vs, out_tree, M, kv_pos,
                                               n_heads, n_kv_heads, D, scale, window, meta);
            else launch_muse_gqa_tree<false>(q, splitk_ws, q_d, kf, vf, kq, ks, vq, vs, out_tree, M, kv_pos,
                                             n_heads, n_kv_heads, D, scale, window, meta);
            // Serial oracle: run each node m as a 1-row single-node tree over its own physical path.
            for (int m = 0; m < M; ++m) {
                df::DdTreePlan one{};
                one.n = plan.depth[m] + 1;
                std::vector<sycl::half> kf1, vf1;
                std::vector<int8_t> kq1, vq1;
                std::vector<sycl::half> ks1, vs1;
                auto copy_row = [&](int r) {
                    const size_t base = size_t(r) * n_kv_heads * D;
                    kf1.insert(kf1.end(), kf_h.begin() + base, kf_h.begin() + base + n_kv_heads * D);
                    vf1.insert(vf1.end(), vf_h.begin() + base, vf_h.begin() + base + n_kv_heads * D);
                    kq1.insert(kq1.end(), kq_h.begin() + base, kq_h.begin() + base + n_kv_heads * D);
                    vq1.insert(vq1.end(), vq_h.begin() + base, vq_h.begin() + base + n_kv_heads * D);
                    const size_t sb = size_t(r) * n_kv_heads * (D / 32);
                    ks1.insert(ks1.end(), ks_h.begin() + sb, ks_h.begin() + sb + n_kv_heads * (D / 32));
                    vs1.insert(vs1.end(), vs_h.begin() + sb, vs_h.begin() + sb + n_kv_heads * (D / 32));
                };
                for (int t = 0; t < kv_pos; ++t) copy_row(t);
                for (int d = 0; d <= plan.depth[m]; ++d) copy_row(kv_pos + plan.anc_row[m][d]);
                auto* kfd = mem.up(kf1), *vfd = mem.up(vf1);
                auto* kqd = mem.up(kq1), *vqd = mem.up(vq1);
                auto* ksd = mem.up(ks1), *vsd = mem.up(vs1);
                df::DdTreePlan single{};
                single.n = 1;
                single.parent[0] = -1;
                df::finalize_tree_plan(single);
                const float* qm = q_d + size_t(m) * n_heads * D;
                float* om = out_ref + size_t(m) * n_heads * D;
                if (q8) launch_muse_gqa_tree<true>(q, splitk_ws, qm, kfd, vfd, kqd, ksd, vqd, vsd, om, 1,
                                                   kv_pos + plan.depth[m], n_heads, n_kv_heads, D, scale,
                                                   window, tree_device_meta(single));
                else launch_muse_gqa_tree<false>(q, splitk_ws, qm, kfd, vfd, kqd, ksd, vqd, vsd, om, 1,
                                                 kv_pos + plan.depth[m], n_heads, n_kv_heads, D, scale,
                                                 window, tree_device_meta(single));
            }
            q.wait_and_throw();
            const auto gt = mem.dn(out_tree, q_h.size()), rf = mem.dn(out_ref, q_h.size());
            check_exact(gt.data(), rf.data(), q_h.size() * sizeof(float),
                        q8 ? "MuseGqaTree16 Q8 0-ULP" : "MuseGqaTree16 F16 0-ULP");
        }
    }

    // 2. Forward in-place CompactMuseKvPathKernel (F16 + Q8, full + SWA ring wrap) & CompactTappedPathKernel.
    constexpr int cap = 2064, kv_heads = 2, D = 128, pos = 100, ring_pos = 2056;
    const int path_rows[6] = {0, 1, 12, 13, 14, 15};
    const size_t full_elems = size_t(256) * kv_heads * D;
    const size_t ring_elems = size_t(2 * cap) * kv_heads * D;
    std::vector<sycl::half> kf0(full_elems), vf0(full_elems), kr0(ring_elems), vr0(ring_elems);
    std::vector<int8_t> kq0(full_elems), vq0(full_elems), kqr0(ring_elems), vqr0(ring_elems);
    std::vector<sycl::half> ks0(full_elems / 32), vs0(full_elems / 32), ksr0(ring_elems / 32), vsr0(ring_elems / 32);
    for (size_t i = 0; i < full_elems; ++i) {
        kf0[i] = sycl::half(float(i % 97) * 0.1f); vf0[i] = sycl::half(float(i % 89) * -0.1f);
        kq0[i] = int8_t((i % 200) - 100); vq0[i] = int8_t(((i * 3) % 200) - 100);
    }
    for (size_t i = 0; i < full_elems / 32; ++i) { ks0[i] = sycl::half(0.02f * float(i % 9 + 1)); vs0[i] = sycl::half(0.03f * float(i % 7 + 1)); }
    for (size_t i = 0; i < ring_elems; ++i) {
        kr0[i] = sycl::half(float(i % 101) * 0.05f); vr0[i] = sycl::half(float(i % 83) * -0.05f);
        kqr0[i] = int8_t((i % 180) - 90); vqr0[i] = int8_t(((i * 5) % 180) - 90);
    }
    for (size_t i = 0; i < ring_elems / 32; ++i) { ksr0[i] = sycl::half(0.01f * float(i % 11 + 1)); vsr0[i] = sycl::half(0.02f * float(i % 5 + 1)); }
    // Mirror the ring halves just as QkPrepTreeKernel does, so unchanged identity rows (path_rows[j] == j) match.
    for (int r = 0; r < cap; ++r) {
        const size_t lo = size_t(r) * kv_heads * D, hi = size_t(r + cap) * kv_heads * D;
        std::copy_n(kr0.data() + lo, kv_heads * D, kr0.data() + hi);
        std::copy_n(vr0.data() + lo, kv_heads * D, vr0.data() + hi);
        std::copy_n(kqr0.data() + lo, kv_heads * D, kqr0.data() + hi);
        std::copy_n(vqr0.data() + lo, kv_heads * D, vqr0.data() + hi);
        const size_t slo = size_t(r) * kv_heads * (D / 32), shi = size_t(r + cap) * kv_heads * (D / 32);
        std::copy_n(ksr0.data() + slo, kv_heads * (D / 32), ksr0.data() + shi);
        std::copy_n(vsr0.data() + slo, kv_heads * (D / 32), vsr0.data() + shi);
    }
    auto* kf = mem.up(kf0); auto* vf = mem.up(vf0); auto* kr = mem.up(kr0); auto* vr = mem.up(vr0);
    auto* kq = mem.up(kq0); auto* vq = mem.up(vq0); auto* kqr = mem.up(kqr0); auto* vqr = mem.up(vqr0);
    auto* ks = mem.up(ks0); auto* vs = mem.up(vs0); auto* ksr = mem.up(ksr0); auto* vsr = mem.up(vsr0);
    std::vector<MuseLayerKvDesc> descs = {{kf, vf, kq, ks, vq, vs, 0}, {kr, vr, kqr, ksr, vqr, vsr, 2048}};
    auto* descs_d = mem.up(descs);
    launch_compact_muse_kv_path<false>(q, descs_d, 2, kv_heads, pos, ring_pos, cap, path_rows, 6);
    launch_compact_muse_kv_path<true>(q, descs_d, 2, kv_heads, pos, ring_pos, cap, path_rows, 6);
    q.wait_and_throw();
    auto kf_out = mem.dn(kf, full_elems), kr_out = mem.dn(kr, ring_elems);
    auto kq_out = mem.dn(kq, full_elems), kqr_out = mem.dn(kqr, ring_elems);
    for (int j = 1; j < 6; ++j) {
        const size_t src = size_t(pos + path_rows[j]) * kv_heads * D;
        const size_t dst = size_t(pos + j) * kv_heads * D;
        check_exact(kf_out.data() + dst, kf0.data() + src, kv_heads * D * sizeof(sycl::half), "compact full f16");
        check_exact(kq_out.data() + dst, kq0.data() + src, kv_heads * D, "compact full q8");
        const size_t rsrc = size_t(ring_pos + path_rows[j]) * kv_heads * D;
        const int rrow = ring_pos + j, twin = rrow < cap ? rrow + cap : rrow - cap;
        check_exact(kr_out.data() + size_t(rrow) * kv_heads * D, kr0.data() + rsrc, kv_heads * D * sizeof(sycl::half), "compact ring f16");
        check_exact(kr_out.data() + size_t(twin) * kv_heads * D, kr0.data() + rsrc, kv_heads * D * sizeof(sycl::half), "compact twin f16");
        check_exact(kqr_out.data() + size_t(rrow) * kv_heads * D, kqr0.data() + rsrc, kv_heads * D, "compact ring q8");
        check_exact(kqr_out.data() + size_t(twin) * kv_heads * D, kqr0.data() + rsrc, kv_heads * D, "compact twin q8");
    }

    // CompactTappedPathKernel (16 rows x 33280 floats).
    std::vector<float> tap0(size_t(16) * df::features);
    for (size_t i = 0; i < tap0.size(); ++i) tap0[i] = float((i % 257) + 1) * 0.25f;
    float* tap_d = mem.up(tap0);
    q.parallel_for(sycl::nd_range<1>(df::features, 256),
                   df::CompactTappedPathKernel{tap_d, tree_path_rows(path_rows, 6), 6}).wait_and_throw();
    auto tap_out = mem.dn(tap_d, tap0.size());
    for (int j = 0; j < 6; ++j)
        check_exact(tap_out.data() + size_t(j) * df::features,
                    tap0.data() + size_t(path_rows[j]) * df::features,
                    df::features * sizeof(float), "compact tapped 16");
}

static int run() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    test_dpas_2m(q);
    test_tree_16_gpu(q);
    std::printf("MUSE_W24O_GPU_PASS\n");
    return 0;
}
} // namespace gpu_test
#endif

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--gpu")) {
#ifndef B70_SHARED_HOST_ONLY
        return gpu_test::run();
#else
        throw std::runtime_error("built host-only");
#endif
    }
    return host_test::run();
}
