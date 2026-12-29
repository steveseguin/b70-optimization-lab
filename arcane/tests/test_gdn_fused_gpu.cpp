// shared/test_gdn_fused_gpu.cpp — Wave-8X device gate for b70::gdn_fused (shared/xe2_gdn_fused.hpp).
//
// The fused single-launch GDN step against the unfused shared/xe2_ops.hpp chain it replaces, bit for bit (0 ULP),
// over successive launches with the graph's commit between them (Qwen4Graph::run_gdn_block_rank,
// commit_or_rollback_recurrent_states_rank, commit_tree_rank, replay_gdn_rank):
//   chain  plain (state in place), MTP ring (conv + SSM rings that wrap), DC-GDN (conv ring + SSM pair; full accept
//          flips the pair, partial accept replays the stored rows), DDTree (branched trees; accepting the final row
//          flips, any other path replays along the path), M = 1..16, XeBit4 FWHT signs on/off, TP = 1/2/4 head
//          counts (grouped and tiled), S = 128 and 64, one-reader geometries (no counters, non-zero V-head offset),
//          fused and separate z layouts;
//   wide   B = 1..64 rows over three steps, slots in a new random order each step, mixing fresh (pos == 0) slots,
//          reused slots and restarted slots.
// Compared after every step: the output rows and the DC replay rows (Q/K/V); after the sequence: every conv slab,
// every SSM slab and the tree slots. Every fused launch must leave all arrival counters at zero, and a second fused
// run must give the same bits. Also checked: an out-of-order queue is refused and the comparator sees a 1-bit flip.
//
// Build (AOT, b70-engine/scripts/build.sh's flags):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -Wall -Wextra -fp-model=precise -ffp-contract=off \
//        -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//        experiments/own-xpu-runtime/shared/test_gdn_fused_gpu.cpp -o test_gdn_fused_gpu
// Run on ONE card:  ZE_AFFINITY_MASK=<card> ./test_gdn_fused_gpu [gate | bench [iters]]
// gate exits 0 only when every case has 0 mismatches (prints "GATE ... => PASS").
#include "kernel_plan_config.hpp"
#include "../src/models/xe2_gdn_fused.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace b70;
namespace gf = b70::gdn_fused;

namespace {

constexpr int kMvMax = 8;   // Qwen4Graph::MV_MAX: rows of one DC-GDN replay slice
constexpr int kSteps = 3;   // successive launches per case
constexpr float kEps = 1e-6f;

// ------------------------------------------------------------------------------------------------ device buffers
template <class T>
struct Dev {
    sycl::queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;
    Dev(sycl::queue& qq, size_t nn) : q(&qq), n(nn) {
        p = sycl::malloc_device<T>(nn ? nn : 1, qq);
        if (!p) throw std::runtime_error("malloc_device failed");
    }
    ~Dev() { if (p) sycl::free(p, *q); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& h, size_t off = 0) {
        if (off + h.size() > n) throw std::runtime_error("upload past the end of a device buffer");
        q->memcpy(p + off, h.data(), h.size() * sizeof(T));
        q->wait_and_throw();
    }
    std::vector<T> down(size_t off = 0, size_t cnt = static_cast<size_t>(-1)) const {
        if (cnt == static_cast<size_t>(-1)) cnt = n - off;
        std::vector<T> h(cnt);
        q->memcpy(h.data(), p + off, cnt * sizeof(T));
        q->wait_and_throw();
        return h;
    }
    void fill_bytes(int v) {
        q->memset(p, v, n * sizeof(T));
        q->wait_and_throw();
    }
};

// ------------------------------------------------------------------------------------------------ comparison
int64_t ordered(uint32_t x) {
    return (x & 0x80000000u) ? -static_cast<int64_t>(x & 0x7FFFFFFFu) : static_cast<int64_t>(x);
}
// Bitwise mismatches of b against a (size mismatch counts every element); max ULP distance into *mu.
long long mismatches(const std::vector<float>& a, const std::vector<float>& b, uint32_t* mu) {
    if (a.size() != b.size()) return static_cast<long long>(std::max(a.size(), b.size()));
    long long bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x == y) continue;
        ++bad;
        const int64_t d = ordered(x) - ordered(y);
        const uint64_t u = static_cast<uint64_t>(d < 0 ? -d : d);
        const uint32_t uc = u > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(u);
        if (mu && uc > *mu) *mu = uc;
    }
    return bad;
}

struct Tally {
    int cases = 0;
    long long bad = 0;
    uint32_t max_ulp = 0;
    int failed_cases = 0;
};
Tally g_tally;

// ------------------------------------------------------------------------------------------------ geometry
struct Geo {
    int S, H_k, H_v, hv_off, hf;
    const char* name;
};
// Local head counts of the Qwen4 GDN layers per rank: H_k = 16, H_v = 32 at TP = 1 (Q/K sharded at TP = 2 / 4),
// HF-grouped (hf = H_v / H_k) or tiled (hf = 0) V-head order; S = 64 variants; one-reader layouts (H_v == H_k, and a
// TP = 2 rank 1 without Q/K sharding: all 16 K heads, V heads 16..31, tiled).
const Geo kGeos[] = {
    {128, 16, 32, 0, 2, "tp1-grp"},  {128, 16, 32, 0, 0, "tp1-tile"},
    {128, 8, 16, 0, 2, "tp2-grp"},   {128, 8, 16, 0, 0, "tp2-tile"},
    {128, 4, 8, 0, 2, "tp4-grp"},    {128, 4, 8, 0, 0, "tp4-tile"},
    {64, 16, 32, 0, 2, "s64-tp1"},   {64, 4, 8, 0, 0, "s64-tp4"},
    {128, 16, 16, 0, 1, "hv=hk"},    {128, 16, 16, 16, 0, "tp2r1-tile"},
};

enum class Mode { Plain, Ring, Dc, Tree };
const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Plain: return "plain";
        case Mode::Ring:  return "ring";
        case Mode::Dc:    return "dc";
        default:          return "tree";
    }
}

// The graph's DDTree plans come from qdf2::finalize_ddtree_meta; these two are such plans (checked again by the
// fused launcher's check_tree_plan). Accepted paths per step: one off the final row (path replay), the final row
// (pair flip), and a short path (replay).
struct TreeSpec {
    DdTreePlan plan;
    int paths[kSteps][kDdTreeRows];
    int path_len[kSteps];
};
TreeSpec make_tree(int which) {
    TreeSpec t{};
    if (which == 0) {   // n = 5: 0 -> 1 -> 2, 0 -> 3 -> 4; node 0 saves slot 0, node 3 restores it; final row 2
        const int8_t parent[] = {-1, 0, 1, 0, 3}, depth[] = {0, 1, 2, 1, 2};
        const uint8_t anc[] = {0x1, 0x3, 0x7, 0x9, 0x19};
        const int8_t save[] = {0, -1, -1, -1, -1}, restore[] = {-1, -1, -1, 0, -1};
        t.plan = ddtree_pack(parent, depth, anc, save, restore, 5, 2);
        const int p0[] = {0, 3, 4}, p1[] = {0, 1, 2}, p2[] = {0};
        std::copy(p0, p0 + 3, t.paths[0]); t.path_len[0] = 3;
        std::copy(p1, p1 + 3, t.paths[1]); t.path_len[1] = 3;
        std::copy(p2, p2 + 1, t.paths[2]); t.path_len[2] = 1;
    } else {            // n = 8: 0 -> 1 -> 2 -> 3, 1 -> 4 -> 5, 0 -> 6 -> 7; slots 0 (node 0) and 1 (node 1); final row 3
        const int8_t parent[] = {-1, 0, 1, 2, 1, 4, 0, 6}, depth[] = {0, 1, 2, 3, 2, 3, 1, 2};
        const uint8_t anc[] = {0x01, 0x03, 0x07, 0x0F, 0x13, 0x33, 0x41, 0xC1};
        const int8_t save[] = {0, 1, -1, -1, -1, -1, -1, -1}, restore[] = {-1, -1, -1, -1, 1, -1, 0, -1};
        t.plan = ddtree_pack(parent, depth, anc, save, restore, 8, 3);
        const int p0[] = {0, 1, 4, 5}, p1[] = {0, 1, 2, 3}, p2[] = {0, 6, 7};
        std::copy(p0, p0 + 4, t.paths[0]); t.path_len[0] = 4;
        std::copy(p1, p1 + 4, t.paths[1]); t.path_len[1] = 4;
        std::copy(p2, p2 + 3, t.paths[2]); t.path_len[2] = 3;
    }
    return t;
}

template <class F>
void with_s(int S, F&& f) {
    if (S == 128) f(std::integral_constant<int, 128>{});
    else          f(std::integral_constant<int, 64>{});
}

// ------------------------------------------------------------------------------------------------ chain cases
struct ChainCase {
    Geo geo;
    Mode mode;
    int M;
    bool signs;
    int tree_id;
    bool sep_z;   // separate z buffer (wqkv + wgate_z) instead of z inside the fused qkv_z rows
};

struct ChainInputs {
    std::vector<float> w, norm, conv0, ssm0;
    std::vector<int8_t> signs;
    std::vector<std::vector<float>> qkvz, z, g, beta;   // per step
};

struct ChainOut {
    std::vector<std::vector<float>> out, replay;   // per step
    std::vector<float> conv, ssm, tree;
    long long ctr_nonzero = 0;                     // fused: counters left non-zero after any launch
};

// One arm (fused or unfused) over kSteps launches with the graph's commit after each.
ChainOut run_chain(sycl::queue& q, const ChainCase& cs, const ChainInputs& in, bool fused) {
    const Geo& G = cs.geo;
    const int S = G.S, M = cs.M;
    const int qk_dim = G.H_k * S, v_dim = G.H_v * S, conv_dim = 2 * qk_dim + v_dim;
    const int in_stride = cs.sep_z ? conv_dim : conv_dim + v_dim;
    const int z_stride = cs.sep_z ? v_dim : conv_dim + v_dim;
    const int z_off = cs.sep_z ? 0 : conv_dim;
    const bool conv_ring = cs.mode != Mode::Plain;
    const bool ssm_ring = cs.mode == Mode::Ring;
    const bool dc = cs.mode == Mode::Dc || cs.mode == Mode::Tree;
    const int n_conv = conv_ring ? 8 : 2;
    const int n_ssm = ssm_ring ? 8 : 2;
    const size_t conv_stride = static_cast<size_t>(conv_dim) * 3;
    const size_t ssm_stride = static_cast<size_t>(G.H_v) * S * S;
    const gf::Plan plan = gf::Plan::make(S, G.H_k, G.H_v, G.hv_off, G.hf);
    if (!plan.fusable()) throw std::runtime_error(std::string("geometry not fusable: ") + G.name);
    const TreeSpec tree = make_tree(cs.tree_id);

    Dev<float> d_w(q, in.w.size()), d_norm(q, in.norm.size()), d_cs(q, in.conv0.size()), d_ss(q, in.ssm0.size());
    Dev<float> d_tree(q, static_cast<size_t>(kDdTreeSlots) * ssm_stride);
    Dev<int8_t> d_sg(q, in.signs.size());
    Dev<float> d_qkvz(q, static_cast<size_t>(M) * in_stride), d_z(q, static_cast<size_t>(M) * v_dim);
    Dev<float> d_out(q, static_cast<size_t>(M) * v_dim), d_tmp(q, static_cast<size_t>(M) * v_dim);
    GdnXmxWorkspace gdn_ws;
    Dev<float> d_q(q, static_cast<size_t>(M) * qk_dim), d_k(q, static_cast<size_t>(M) * qk_dim), d_v(q, static_cast<size_t>(M) * v_dim);
    Dev<float> d_g(q, static_cast<size_t>(M) * G.H_v), d_b(q, static_cast<size_t>(M) * G.H_v);
    // DC-GDN replay slice: Q[MV * qk] | K[MV * qk] | V[MV * v] | g[MV * hv] | beta[MV * hv] (graph layout).
    const size_t rp_q = 0, rp_k = rp_q + static_cast<size_t>(kMvMax) * qk_dim, rp_v = rp_k + static_cast<size_t>(kMvMax) * qk_dim;
    const size_t rp_g = rp_v + static_cast<size_t>(kMvMax) * v_dim, rp_b = rp_g + static_cast<size_t>(kMvMax) * G.H_v;
    const size_t rp_n = rp_b + static_cast<size_t>(kMvMax) * G.H_v;
    Dev<float> d_rp(q, rp_n), d_gout(q, static_cast<size_t>(kMvMax) * v_dim);
    const size_t n_ctr = plan.counters_needed(1);
    Dev<uint32_t> d_ctr(q, n_ctr);
    d_w.up(in.w); d_norm.up(in.norm); d_cs.up(in.conv0); d_ss.up(in.ssm0); d_sg.up(in.signs);
    d_tree.fill_bytes(0); d_rp.fill_bytes(0); d_ctr.fill_bytes(0);

    int ac = conv_ring ? 5 : 1;   // active conv slab (ring: 5 of 8, so M >= 4 wraps)
    int as = ssm_ring ? 6 : 1;    // active SSM slab (ring: 6 of 8)
    ChainOut o;
    for (int s = 0; s < kSteps; ++s) {
        d_qkvz.up(in.qkvz[s]);
        if (cs.sep_z) d_z.up(in.z[s]);
        float* q_buf = dc ? d_rp.p + rp_q : d_q.p;
        float* k_buf = dc ? d_rp.p + rp_k : d_k.p;
        float* v_buf = dc ? d_rp.p + rp_v : d_v.p;
        float* g_buf = dc ? d_rp.p + rp_g : d_g.p;
        float* b_buf = dc ? d_rp.p + rp_b : d_b.p;
        q.memcpy(g_buf, in.g[s].data(), in.g[s].size() * sizeof(float));
        q.memcpy(b_buf, in.beta[s].data(), in.beta[s].size() * sizeof(float));
        q.memset(d_out.p, 0xFF, d_out.n * sizeof(float));
        q.wait_and_throw();
        const float* z_ptr = cs.sep_z ? d_z.p : d_qkvz.p;
        float* conv_ptr = conv_ring ? d_cs.p : (d_cs.p + static_cast<size_t>(ac) * conv_stride);
        float* ssm_in = ssm_ring ? d_ss.p : (d_ss.p + static_cast<size_t>(as) * ssm_stride);
        float* final_dst = dc ? (d_ss.p + static_cast<size_t>(as ^ 1) * ssm_stride) : nullptr;
        const int8_t* sg = cs.signs ? d_sg.p : nullptr;
        if (!fused) {
            with_s(S, [&](auto s_tag) {
                constexpr int SC = decltype(s_tag)::value;
                const int8_t* sg_s = (SC == 128) ? sg : nullptr;
                if (cs.mode == Mode::Tree) {
                    launch_conv1d_silu_l2norm_split_tree<SC>(q, d_qkvz.p, in_stride, d_w.p, d_cs.p, q_buf, k_buf, v_buf, M,
                                                             G.H_k, G.H_v, kEps, conv_stride, n_conv, ac, tree.plan);
                    launch_gdn_step_norm_sig_qwen4_tree<SC>(q, q_buf, k_buf, v_buf, g_buf, b_buf, z_ptr, z_stride, z_off,
                                                            d_norm.p, ssm_in, d_out.p, M, G.H_k, G.H_v, G.hv_off, kEps,
                                                            final_dst, G.hf, sg_s, 0, d_tree.p, tree.plan);
                    return;
                }
                launch_conv1d_silu_l2norm_split_strided<SC>(q, d_qkvz.p, in_stride, d_w.p, conv_ptr, q_buf, k_buf, v_buf, M,
                                                            G.H_k, G.H_v, kEps, nullptr, conv_stride,
                                                            conv_ring ? n_conv : 0, ac);
                if (M <= 8) {
                    launch_gdn_step_norm_sig_qwen4_impl<SC>(q, q_buf, k_buf, v_buf, g_buf, b_buf, z_ptr, z_stride, z_off,
                                                            d_norm.p, ssm_in, d_out.p, M, G.H_k, G.H_v, G.hv_off, kEps,
                                                            nullptr, ssm_stride, ssm_ring ? n_ssm : 0, as, final_dst,
                                                            G.hf, sg_s, 0);
                } else {   // the graph's M > 8 chain: sequential recurrence + separate gated norm (no FWHT)
                    launch_gdn_step_qwen4_impl<SC>(q, q_buf, k_buf, v_buf, g_buf, b_buf, ssm_in, d_tmp.p, M, G.H_k, G.H_v,
                                                   G.hv_off, nullptr, ssm_stride, ssm_ring ? n_ssm : 0, as, final_dst, G.hf, 0u, &gdn_ws,
                                                   kernel_plan::ops_dispatch_plan());
                    launch_gated_rmsnorm_sigmoid_strided(q, d_tmp.p, z_ptr, z_stride, z_off, d_norm.p, d_out.p, M, G.H_v,
                                                         SC, kEps);
                }
            });
        } else {
            gf::StepArgs a;
            a.qkvz_in = d_qkvz.p; a.in_row_stride = in_stride; a.conv_w = d_w.p;
            a.conv_state = conv_ptr; a.conv_snap_stride = conv_stride; a.conv_ring_n = conv_ring ? n_conv : 0;
            a.conv_ring_active = ac;
            a.g = g_buf; a.beta = b_buf;
            a.z_base = z_ptr; a.z_row_stride = z_stride; a.z_col_offset = z_off; a.ssm_norm = d_norm.p;
            a.ssm_state = ssm_in; a.ssm_snap_stride = ssm_stride; a.ssm_ring_n = ssm_ring ? n_ssm : 0;
            a.ssm_ring_active = as; a.final_only_dst = final_dst; a.norm_out = d_out.p;
            a.xebit4_signs = (S == 128) ? sg : nullptr; a.xebit4_sign_off = 0;
            a.q_store = dc ? q_buf : nullptr; a.k_store = dc ? k_buf : nullptr; a.v_store = dc ? v_buf : nullptr;
            a.M = M; a.eps = kEps;
            a.qk_arrive = n_ctr ? d_ctr.p : nullptr; a.qk_arrive_count = n_ctr;
            with_s(S, [&](auto s_tag) {
                constexpr int SC = decltype(s_tag)::value;
                if (cs.mode == Mode::Tree) gf::launch_step_tree<SC>(q, plan, a, d_tree.p, tree.plan);
                else                       gf::launch_step<SC>(q, plan, a);
            });
        }
        q.wait_and_throw();
        o.out.push_back(d_out.down());
        if (dc) {   // Q/K/V replay rows of this verify (g / beta are inputs)
            std::vector<float> rp = d_rp.down(0, static_cast<size_t>(M) * qk_dim);
            const auto k_rows = d_rp.down(rp_k, static_cast<size_t>(M) * qk_dim);
            const auto v_rows = d_rp.down(rp_v, static_cast<size_t>(M) * v_dim);
            rp.insert(rp.end(), k_rows.begin(), k_rows.end());
            rp.insert(rp.end(), v_rows.begin(), v_rows.end());
            o.replay.push_back(std::move(rp));
        }
        if (fused && n_ctr) {
            for (uint32_t c : d_ctr.down()) o.ctr_nonzero += (c != 0u) ? 1 : 0;
        }

        // ---- commit (identical code in both arms) ----
        auto replay = [&](int k, uint32_t row_map4) {
            float* ssm_ptr = d_ss.p + static_cast<size_t>(as) * ssm_stride;
            with_s(S, [&](auto s_tag) {
                constexpr int SC = decltype(s_tag)::value;
                launch_gdn_step_qwen4_impl<SC>(q, q_buf, k_buf, v_buf, g_buf, b_buf, ssm_ptr, d_gout.p, k, G.H_k, G.H_v,
                                               G.hv_off, nullptr, 0, 0, 0, nullptr, G.hf, row_map4, &gdn_ws, kernel_plan::ops_dispatch_plan());
            });
        };
        if (cs.mode == Mode::Ring) {
            const int k = (s == 0) ? M : ((s == 1) ? 1 : (M + 1) / 2);
            ac = (ac + k - 1) % n_conv;
            as = (as + k - 1) % n_ssm;
        } else if (cs.mode == Mode::Dc) {
            const int k = (s == 0) ? (M + 1) / 2 : ((s == 1) ? M : 1);   // partial, full, reject-all
            ac = (ac + k - 1) % n_conv;
            if (k == M) as ^= 1;
            else replay(k, 0u);
        } else if (cs.mode == Mode::Tree) {
            const int k = tree.path_len[s];
            int32_t path[kDdTreeRows];
            for (int j = 0; j < k; ++j) path[j] = tree.paths[s][j];
            const uint32_t path4 = ddtree_pack_path(path, k);
            const int last = path[k - 1];
            ac = (ac + last) % n_conv;
            if (last == tree.plan.final_row) as ^= 1;
            else replay(k, path4);
        }
        q.wait_and_throw();
    }
    o.conv = d_cs.down();
    o.ssm = d_ss.down();
    o.tree = d_tree.down();
    return o;
}

bool run_chain_case(sycl::queue& q, const ChainCase& cs) {
    const Geo& G = cs.geo;
    const int S = G.S, M = cs.M;
    const int qk_dim = G.H_k * S, v_dim = G.H_v * S, conv_dim = 2 * qk_dim + v_dim;
    const int in_stride = cs.sep_z ? conv_dim : conv_dim + v_dim;
    const bool conv_ring = cs.mode != Mode::Plain;
    const int n_conv = conv_ring ? 8 : 2, n_ssm = (cs.mode == Mode::Ring) ? 8 : 2;
    std::mt19937 rng(1234u + 97u * static_cast<unsigned>(M) + 7u * static_cast<unsigned>(cs.mode) +
                     13u * static_cast<unsigned>(G.H_v) + static_cast<unsigned>(S) + 31u * static_cast<unsigned>(G.hf) +
                     101u * static_cast<unsigned>(G.hv_off) + (cs.signs ? 5u : 0u) + (cs.sep_z ? 11u : 0u) +
                     17u * static_cast<unsigned>(cs.tree_id));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    ChainInputs in;
    in.w.resize(static_cast<size_t>(conv_dim) * 4);
    in.norm.resize(static_cast<size_t>(S));
    in.conv0.resize(static_cast<size_t>(n_conv) * conv_dim * 3);
    in.ssm0.resize(static_cast<size_t>(n_ssm) * G.H_v * S * S);
    in.signs.resize(static_cast<size_t>(G.H_v) * S);
    for (auto& x : in.w) x = nd(rng) * 0.5f;
    for (auto& x : in.norm) x = 1.0f + 0.2f * nd(rng);
    for (auto& x : in.conv0) x = nd(rng) * 1.5f;
    for (auto& x : in.ssm0) x = 0.1f * nd(rng);
    for (auto& x : in.signs) x = (rng() & 1u) ? int8_t(1) : int8_t(-1);
    for (int s = 0; s < kSteps; ++s) {
        std::vector<float> qkvz(static_cast<size_t>(M) * in_stride), z(static_cast<size_t>(M) * v_dim),
            g(static_cast<size_t>(M) * G.H_v), b(static_cast<size_t>(M) * G.H_v);
        for (auto& x : qkvz) x = nd(rng) * 1.5f;
        for (auto& x : z) x = nd(rng) * 1.5f;
        for (auto& x : g) x = -3.0f * ud(rng) - 0.01f;
        for (auto& x : b) x = ud(rng);
        qkvz[0] = 25.0f;                        // large / small activations: exp and rsqrt edge paths
        if (qkvz.size() > 5) qkvz[5] = -30.0f;
        in.qkvz.push_back(std::move(qkvz));
        in.z.push_back(std::move(z));
        in.g.push_back(std::move(g));
        in.beta.push_back(std::move(b));
    }
    const ChainOut ref = run_chain(q, cs, in, false);
    const ChainOut f1 = run_chain(q, cs, in, true);
    const ChainOut f2 = run_chain(q, cs, in, true);
    uint32_t mu = 0;
    long long b_out = 0, b_rp = 0, b_det = 0;
    for (int s = 0; s < kSteps; ++s) {
        b_out += mismatches(ref.out[s], f1.out[s], &mu);
        b_det += mismatches(f1.out[s], f2.out[s], nullptr);
    }
    for (size_t s = 0; s < ref.replay.size(); ++s) {
        b_rp += mismatches(ref.replay[s], f1.replay[s], &mu);
        b_det += mismatches(f1.replay[s], f2.replay[s], nullptr);
    }
    if (ref.replay.size() != f1.replay.size()) ++b_rp;
    const long long b_cs = mismatches(ref.conv, f1.conv, &mu);
    const long long b_ss = mismatches(ref.ssm, f1.ssm, &mu);
    const long long b_tr = mismatches(ref.tree, f1.tree, &mu);
    b_det += mismatches(f1.conv, f2.conv, nullptr) + mismatches(f1.ssm, f2.ssm, nullptr) +
             mismatches(f1.tree, f2.tree, nullptr);
    // Sanity: the sequence changed the conv and SSM state and produced finite outputs.
    long long conv_changed = 0, ssm_changed = 0;
    for (size_t i = 0; i < in.conv0.size(); ++i) conv_changed += (ref.conv[i] != in.conv0[i]) ? 1 : 0;
    for (size_t i = 0; i < in.ssm0.size(); ++i) ssm_changed += (ref.ssm[i] != in.ssm0[i]) ? 1 : 0;
    bool finite = true;
    for (const auto& o : ref.out)
        for (float x : o) finite = finite && std::isfinite(x);
    const long long ctr = f1.ctr_nonzero + f2.ctr_nonzero;
    const long long bad = b_out + b_rp + b_cs + b_ss + b_tr + b_det + ctr + (finite ? 0 : 1) + (conv_changed > 0 ? 0 : 1) +
                          (ssm_changed > 0 ? 0 : 1);
    ++g_tally.cases;
    g_tally.bad += bad;
    g_tally.failed_cases += bad ? 1 : 0;
    if (mu > g_tally.max_ulp) g_tally.max_ulp = mu;
    std::printf("%-10s %-5s M=%2d signs=%d tree=%d z=%s | out %lld replay %lld conv %lld ssm %lld tree %lld det %lld "
                "ctr!=0 %lld finite %d changed conv %lld ssm %lld | max_ulp %u %s\n",
                G.name, mode_name(cs.mode), M, cs.signs ? 1 : 0, cs.mode == Mode::Tree ? cs.tree_id : -1,
                cs.sep_z ? "sep" : "qkvz", b_out, b_rp, b_cs, b_ss, b_tr, b_det, ctr, finite ? 1 : 0, conv_changed,
                ssm_changed, mu, bad ? "FAIL" : "ok");
    std::fflush(stdout);
    return bad == 0;
}

// ------------------------------------------------------------------------------------------------ wide cases
struct WideOut {
    std::vector<std::vector<float>> out;
    std::vector<float> conv, ssm;
    long long ctr_nonzero = 0;
};

bool run_wide_case(sycl::queue& q, const Geo& G, int B, bool sep_z) {
    const int S = G.S;
    const int qk_dim = G.H_k * S, v_dim = G.H_v * S, conv_dim = 2 * qk_dim + v_dim;
    const int in_stride = sep_z ? conv_dim : conv_dim + v_dim;
    const int z_stride = sep_z ? v_dim : conv_dim + v_dim, z_off = sep_z ? 0 : conv_dim;
    const int NS = std::min(B + 5, gf::kMaxWideRows);   // slot pool (graph: wide_slots)
    const size_t conv_stride = static_cast<size_t>(conv_dim) * 3, ssm_stride = static_cast<size_t>(G.H_v) * S * S;
    const gf::Plan plan = gf::Plan::make(S, G.H_k, G.H_v, G.hv_off, G.hf);
    if (!plan.fusable()) throw std::runtime_error(std::string("geometry not fusable: ") + G.name);
    std::mt19937 rng(777u + 31u * static_cast<unsigned>(B) + 13u * static_cast<unsigned>(G.H_v) + static_cast<unsigned>(S) +
                     7u * static_cast<unsigned>(G.hf) + 101u * static_cast<unsigned>(G.hv_off) + (sep_z ? 3u : 0u));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::vector<float> w(static_cast<size_t>(conv_dim) * 4), norm(static_cast<size_t>(S)),
        conv0(static_cast<size_t>(NS) * conv_stride), ssm0(static_cast<size_t>(NS) * ssm_stride);
    for (auto& x : w) x = nd(rng) * 0.5f;
    for (auto& x : norm) x = 1.0f + 0.2f * nd(rng);
    for (auto& x : conv0) x = nd(rng) * 1.5f;
    for (auto& x : ssm0) x = 0.1f * nd(rng);
    // Per step: a fresh random order of the slot pool (first B used), positions: a slot never used before starts
    // fresh or (every other row) with random prior history; a used slot continues, except every fourth row which
    // restarts a new sequence (pos == 0) on it. The pattern shifts by one row per step, so B = 1 sees both kinds.
    std::vector<std::vector<int32_t>> slots(kSteps), pos(kSteps);
    std::vector<std::vector<float>> qkvz(kSteps), zs(kSteps), gs(kSteps), bs(kSteps);
    std::vector<int> used(static_cast<size_t>(NS), 0);
    for (int s = 0; s < kSteps; ++s) {
        std::vector<int32_t> perm(static_cast<size_t>(NS));
        for (int i = 0; i < NS; ++i) perm[static_cast<size_t>(i)] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        perm.resize(static_cast<size_t>(B));
        slots[s] = perm;
        pos[s].resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            const int sl = perm[static_cast<size_t>(b)];
            int p;
            if (used[static_cast<size_t>(sl)] > 0) p = ((b + s) % 4 == 3) ? 0 : 3 + used[static_cast<size_t>(sl)] + b;
            else p = ((b + s) % 2 == 1) ? 0 : 7 + b;
            pos[s][static_cast<size_t>(b)] = p;
            used[static_cast<size_t>(sl)] += 1;
        }
        qkvz[s].resize(static_cast<size_t>(B) * in_stride);
        zs[s].resize(static_cast<size_t>(B) * v_dim);
        gs[s].resize(static_cast<size_t>(B) * G.H_v);
        bs[s].resize(static_cast<size_t>(B) * G.H_v);
        for (auto& x : qkvz[s]) x = nd(rng) * 1.5f;
        for (auto& x : zs[s]) x = nd(rng) * 1.5f;
        for (auto& x : gs[s]) x = -3.0f * ud(rng) - 0.01f;
        for (auto& x : bs[s]) x = ud(rng);
    }
    Dev<float> d_w(q, w.size()), d_norm(q, norm.size());
    d_w.up(w);
    d_norm.up(norm);
    const size_t n_ctr = plan.counters_needed(B);   // exactly B x H_k (graph: wide_slots x hk_local >= it)
    auto run = [&](bool fused) {
        Dev<float> d_cs(q, conv0.size()), d_ss(q, ssm0.size());
        Dev<float> d_qkvz(q, static_cast<size_t>(B) * in_stride), d_z(q, static_cast<size_t>(B) * v_dim);
        Dev<float> d_g(q, static_cast<size_t>(B) * G.H_v), d_b(q, static_cast<size_t>(B) * G.H_v);
        Dev<float> d_out(q, static_cast<size_t>(B) * v_dim), d_tmp(q, static_cast<size_t>(B) * v_dim);
        Dev<float> qb(q, static_cast<size_t>(B) * qk_dim), kb(q, static_cast<size_t>(B) * qk_dim), vb(q, static_cast<size_t>(B) * v_dim);
        Dev<int32_t> d_slots(q, static_cast<size_t>(B)), d_pos(q, static_cast<size_t>(B));
        Dev<uint32_t> d_ctr(q, n_ctr);
        d_cs.up(conv0); d_ss.up(ssm0); d_ctr.fill_bytes(0);
        WideOut o;
        for (int s = 0; s < kSteps; ++s) {
            d_qkvz.up(qkvz[s]);
            if (sep_z) d_z.up(zs[s]);
            d_g.up(gs[s]); d_b.up(bs[s]); d_slots.up(slots[s]); d_pos.up(pos[s]);
            d_out.fill_bytes(0xFF);
            const float* z_ptr = sep_z ? d_z.p : d_qkvz.p;
            if (!fused) {
                launch_conv1d_silu_split_strided_wide(q, d_qkvz.p, in_stride, d_w.p, d_cs.p, conv_stride, qb.p, kb.p, vb.p, B,
                                                      qk_dim, v_dim, d_slots.p, d_pos.p);
                launch_head_l2_norm(q, qb.p, B, G.H_k, S, kEps);
                launch_head_l2_norm(q, kb.p, B, G.H_k, S, kEps);
                launch_gdn_step_qwen4_wide(q, qb.p, kb.p, vb.p, d_g.p, d_b.p, d_ss.p, ssm_stride, d_tmp.p, B, G.H_k, G.H_v,
                                           S, G.hv_off, d_slots.p, d_pos.p, G.hf);
                launch_gated_rmsnorm_sigmoid_strided(q, d_tmp.p, z_ptr, z_stride, z_off, d_norm.p, d_out.p, B, G.H_v, S, kEps);
            } else {
                gf::WideArgs a;
                a.qkvz_in = d_qkvz.p; a.in_row_stride = in_stride; a.conv_w = d_w.p; a.conv_state = d_cs.p;
                a.conv_slot_stride = conv_stride; a.g = d_g.p; a.beta = d_b.p; a.z_base = z_ptr; a.z_row_stride = z_stride;
                a.z_col_offset = z_off; a.ssm_norm = d_norm.p; a.ssm_state = d_ss.p; a.ssm_slot_stride = ssm_stride;
                a.norm_out = d_out.p; a.d_slots = d_slots.p; a.d_pos = d_pos.p; a.B = B; a.eps = kEps;
                a.qk_arrive = n_ctr ? d_ctr.p : nullptr; a.qk_arrive_count = n_ctr;
                with_s(S, [&](auto s_tag) { gf::launch_wide<decltype(s_tag)::value>(q, plan, a); });
            }
            q.wait_and_throw();
            o.out.push_back(d_out.down());
            if (fused && n_ctr)
                for (uint32_t c : d_ctr.down()) o.ctr_nonzero += (c != 0u) ? 1 : 0;
        }
        o.conv = d_cs.down();
        o.ssm = d_ss.down();
        return o;
    };
    const WideOut ref = run(false), f1 = run(true), f2 = run(true);
    uint32_t mu = 0;
    long long b_out = 0, b_det = 0;
    for (int s = 0; s < kSteps; ++s) {
        b_out += mismatches(ref.out[s], f1.out[s], &mu);
        b_det += mismatches(f1.out[s], f2.out[s], nullptr);
    }
    const long long b_cs = mismatches(ref.conv, f1.conv, &mu), b_ss = mismatches(ref.ssm, f1.ssm, &mu);
    b_det += mismatches(f1.conv, f2.conv, nullptr) + mismatches(f1.ssm, f2.ssm, nullptr);
    long long conv_changed = 0;
    for (size_t i = 0; i < conv0.size(); ++i) conv_changed += (ref.conv[i] != conv0[i]) ? 1 : 0;
    int fresh = 0, reused = 0;
    for (int s = 0; s < kSteps; ++s)
        for (int b = 0; b < B; ++b) (pos[s][static_cast<size_t>(b)] == 0 ? fresh : reused) += 1;
    const long long ctr = f1.ctr_nonzero + f2.ctr_nonzero;
    const long long bad = b_out + b_cs + b_ss + b_det + ctr + (conv_changed > 0 ? 0 : 1);
    ++g_tally.cases;
    g_tally.bad += bad;
    g_tally.failed_cases += bad ? 1 : 0;
    if (mu > g_tally.max_ulp) g_tally.max_ulp = mu;
    std::printf("%-10s wide  B=%2d z=%s rows fresh %d reused %d | out %lld conv %lld ssm %lld det %lld ctr!=0 %lld "
                "changed conv %lld | max_ulp %u %s\n",
                G.name, B, sep_z ? "sep" : "qkvz", fresh, reused, b_out, b_cs, b_ss, b_det, ctr, conv_changed, mu,
                bad ? "FAIL" : "ok");
    std::fflush(stdout);
    return bad == 0;
}

// ------------------------------------------------------------------------------------------------ self checks
bool self_checks(sycl::queue& q) {
    bool ok = true;
    {   // comparator: a one-bit flip is one mismatch of one ULP; a sign flip of 0.0f is one mismatch
        std::vector<float> a = {1.0f, -2.5f, 0.0f, 3.0e-8f}, b = a;
        uint32_t x;
        std::memcpy(&x, &b[1], 4); x ^= 1u; std::memcpy(&b[1], &x, 4);
        uint32_t mu = 0;
        ok = ok && mismatches(a, b, &mu) == 1 && mu == 1;
        b = a; b[2] = -0.0f; mu = 0;
        ok = ok && mismatches(a, b, &mu) == 1;
        std::printf("self-check comparator: %s\n", ok ? "ok" : "FAIL");
    }
    {   // an out-of-order queue is refused before anything is submitted
        const Geo G = kGeos[0];
        const gf::Plan plan = gf::Plan::make(G.S, G.H_k, G.H_v, G.hv_off, G.hf);
        const int conv_dim = plan.conv_dim(), v_dim = plan.v_dim();
        Dev<float> buf(q, static_cast<size_t>(conv_dim + v_dim) * 4);
        Dev<uint32_t> ctr(q, plan.counters_needed(1));
        gf::StepArgs a;
        a.qkvz_in = buf.p; a.in_row_stride = conv_dim + v_dim; a.conv_w = buf.p; a.conv_state = buf.p; a.g = buf.p;
        a.beta = buf.p; a.z_base = buf.p; a.z_row_stride = conv_dim + v_dim; a.z_col_offset = conv_dim;
        a.ssm_norm = buf.p; a.ssm_state = buf.p; a.norm_out = buf.p; a.M = 1; a.eps = kEps;
        a.qk_arrive = ctr.p; a.qk_arrive_count = ctr.n;
        sycl::queue qo(q.get_context(), q.get_device());   // default queue: out of order
        bool refused = false;
        try {
            gf::launch_step<128>(qo, plan, a);
        } catch (const std::invalid_argument& e) {
            refused = std::strstr(e.what(), "in-order") != nullptr;
        }
        bool refused_wide = false;
        gf::WideArgs w;
        Dev<int32_t> sl(q, 1);
        w.qkvz_in = buf.p; w.in_row_stride = conv_dim + v_dim; w.conv_w = buf.p; w.conv_state = buf.p;
        w.conv_slot_stride = static_cast<size_t>(conv_dim) * 3; w.g = buf.p; w.beta = buf.p; w.z_base = buf.p;
        w.z_row_stride = conv_dim + v_dim; w.z_col_offset = conv_dim; w.ssm_norm = buf.p; w.ssm_state = buf.p;
        w.ssm_slot_stride = static_cast<size_t>(plan.H_v()) * 128 * 128; w.norm_out = buf.p; w.d_slots = sl.p;
        w.d_pos = sl.p; w.B = 1; w.eps = kEps; w.qk_arrive = ctr.p; w.qk_arrive_count = ctr.n;
        try {
            gf::launch_wide<128>(qo, plan, w);
        } catch (const std::invalid_argument& e) {
            refused_wide = std::strstr(e.what(), "in-order") != nullptr;
        }
        std::printf("self-check out-of-order queue refused: step %s, wide %s\n", refused ? "ok" : "FAIL",
                    refused_wide ? "ok" : "FAIL");
        ok = ok && refused && refused_wide;
    }
    return ok;
}

// ------------------------------------------------------------------------------------------------ bench
// 30 layers back to back (one decode step's GDN layers), ABBA legacy chain / fused, microseconds per step.
void bench(sycl::queue& q, const Geo& G, Mode mode, int M, int iters, bool signs) {
    const int S = G.S, L = 30;
    const int qk_dim = G.H_k * S, v_dim = G.H_v * S, conv_dim = 2 * qk_dim + v_dim, in_stride = conv_dim + v_dim;
    const bool conv_ring = mode != Mode::Plain;
    const int n_conv = conv_ring ? 8 : 1, n_ssm = (mode == Mode::Dc) ? 2 : 1;
    const size_t conv_stride = static_cast<size_t>(conv_dim) * 3, ssm_stride = static_cast<size_t>(G.H_v) * S * S;
    const gf::Plan plan = gf::Plan::make(S, G.H_k, G.H_v, G.hv_off, G.hf);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto filled = [&](size_t n, float sc, float off) {
        std::vector<float> h(n);
        for (auto& x : h) x = off + sc * nd(rng);
        return h;
    };
    Dev<float> d_qkvz(q, static_cast<size_t>(M) * in_stride);
    d_qkvz.up(filled(d_qkvz.n, 1.0f, 0.0f));
    std::vector<std::unique_ptr<Dev<float>>> w, cs, ss, nrm;
    for (int l = 0; l < L; ++l) {
        w.emplace_back(new Dev<float>(q, static_cast<size_t>(conv_dim) * 4)); w.back()->up(filled(w.back()->n, 0.3f, 0.0f));
        cs.emplace_back(new Dev<float>(q, n_conv * conv_stride)); cs.back()->up(filled(cs.back()->n, 0.5f, 0.0f));
        ss.emplace_back(new Dev<float>(q, n_ssm * ssm_stride)); ss.back()->up(filled(ss.back()->n, 0.05f, 0.0f));
        nrm.emplace_back(new Dev<float>(q, static_cast<size_t>(S))); nrm.back()->up(filled(S, 0.1f, 1.0f));
    }
    Dev<float> d_g(q, static_cast<size_t>(M) * G.H_v), d_b(q, static_cast<size_t>(M) * G.H_v), d_out(q, static_cast<size_t>(M) * v_dim);
    d_g.up(filled(d_g.n, 0.1f, -0.5f));
    d_b.up(filled(d_b.n, 0.1f, 0.5f));
    Dev<float> qb(q, static_cast<size_t>(kMvMax) * qk_dim), kb(q, static_cast<size_t>(kMvMax) * qk_dim), vb(q, static_cast<size_t>(kMvMax) * v_dim);
    Dev<int8_t> d_sg(q, static_cast<size_t>(G.H_v) * S);
    q.memset(d_sg.p, 1, d_sg.n);
    Dev<uint32_t> d_ctr(q, plan.counters_needed(1));
    d_ctr.fill_bytes(0);
    const bool dc = (mode == Mode::Dc);
    auto legacy = [&](int l) {
        float* final_dst = dc ? ss[l]->p + ssm_stride : nullptr;
        with_s(S, [&](auto s_tag) {
            constexpr int SC = decltype(s_tag)::value;
            launch_conv1d_silu_l2norm_split_strided<SC>(q, d_qkvz.p, in_stride, w[l]->p, cs[l]->p, qb.p, kb.p, vb.p, M, G.H_k,
                                                        G.H_v, kEps, nullptr, conv_stride, conv_ring ? n_conv : 0, 0);
            launch_gdn_step_norm_sig_qwen4_impl<SC>(q, qb.p, kb.p, vb.p, d_g.p, d_b.p, d_qkvz.p, in_stride, conv_dim, nrm[l]->p,
                                                    ss[l]->p, d_out.p, M, G.H_k, G.H_v, G.hv_off, kEps, nullptr, ssm_stride, 0, 0,
                                                    final_dst, G.hf, (signs && SC == 128) ? d_sg.p : nullptr, 0);
        });
    };
    auto fused = [&](int l) {
        gf::StepArgs a;
        a.qkvz_in = d_qkvz.p; a.in_row_stride = in_stride; a.conv_w = w[l]->p; a.conv_state = cs[l]->p;
        a.conv_snap_stride = conv_stride; a.conv_ring_n = conv_ring ? n_conv : 0; a.conv_ring_active = 0;
        a.g = d_g.p; a.beta = d_b.p; a.z_base = d_qkvz.p; a.z_row_stride = in_stride; a.z_col_offset = conv_dim;
        a.ssm_norm = nrm[l]->p; a.ssm_state = ss[l]->p; a.ssm_snap_stride = ssm_stride;
        a.final_only_dst = dc ? ss[l]->p + ssm_stride : nullptr; a.norm_out = d_out.p;
        a.xebit4_signs = (signs && S == 128) ? d_sg.p : nullptr;
        a.q_store = dc ? qb.p : nullptr; a.k_store = dc ? kb.p : nullptr; a.v_store = dc ? vb.p : nullptr;
        a.M = M; a.eps = kEps; a.qk_arrive = d_ctr.n ? d_ctr.p : nullptr; a.qk_arrive_count = d_ctr.n;
        with_s(S, [&](auto s_tag) { gf::launch_step<decltype(s_tag)::value>(q, plan, a); });
    };
    auto timeit = [&](auto&& fn) {
        for (int l = 0; l < L; ++l) fn(l);
        q.wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            for (int l = 0; l < L; ++l) fn(l);
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    const double a1 = timeit(legacy), b1 = timeit(fused), b2 = timeit(fused), a2 = timeit(legacy);
    const double A = 0.5 * (a1 + a2), Bt = 0.5 * (b1 + b2);
    std::printf("bench %-9s %-5s M=%d signs=%d : legacy %8.1f us/30L (%.2f us/L)  fused %8.1f us/30L (%.2f us/L)  saved %6.1f "
                "us/step (%.2fx)  [A %.1f/%.1f B %.1f/%.1f]\n",
                G.name, mode_name(mode), M, signs ? 1 : 0, A, A / L, Bt, Bt / L, A - Bt, A / Bt, a1, a2, b1, b2);
    std::fflush(stdout);
}

void bench_wide(sycl::queue& q, const Geo& G, int B, int iters) {
    const int S = G.S, L = 30;
    const int qk_dim = G.H_k * S, v_dim = G.H_v * S, conv_dim = 2 * qk_dim + v_dim, in_stride = conv_dim + v_dim;
    const size_t conv_stride = static_cast<size_t>(conv_dim) * 3, ssm_stride = static_cast<size_t>(G.H_v) * S * S;
    const gf::Plan plan = gf::Plan::make(S, G.H_k, G.H_v, G.hv_off, G.hf);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto filled = [&](size_t n, float sc, float off) {
        std::vector<float> h(n);
        for (auto& x : h) x = off + sc * nd(rng);
        return h;
    };
    Dev<float> d_qkvz(q, static_cast<size_t>(B) * in_stride);
    d_qkvz.up(filled(d_qkvz.n, 1.0f, 0.0f));
    std::vector<std::unique_ptr<Dev<float>>> w, cs, ss, nrm;
    for (int l = 0; l < L; ++l) {
        w.emplace_back(new Dev<float>(q, static_cast<size_t>(conv_dim) * 4)); w.back()->up(filled(w.back()->n, 0.3f, 0.0f));
        cs.emplace_back(new Dev<float>(q, B * conv_stride)); cs.back()->up(filled(cs.back()->n, 0.5f, 0.0f));
        ss.emplace_back(new Dev<float>(q, B * ssm_stride)); ss.back()->up(filled(ss.back()->n, 0.05f, 0.0f));
        nrm.emplace_back(new Dev<float>(q, static_cast<size_t>(S))); nrm.back()->up(filled(S, 0.1f, 1.0f));
    }
    Dev<float> d_g(q, static_cast<size_t>(B) * G.H_v), d_b(q, static_cast<size_t>(B) * G.H_v);
    d_g.up(filled(d_g.n, 0.1f, -0.5f));
    d_b.up(filled(d_b.n, 0.1f, 0.5f));
    Dev<float> d_out(q, static_cast<size_t>(B) * v_dim), d_tmp(q, static_cast<size_t>(B) * v_dim);
    Dev<float> qb(q, static_cast<size_t>(B) * qk_dim), kb(q, static_cast<size_t>(B) * qk_dim), vb(q, static_cast<size_t>(B) * v_dim);
    std::vector<int32_t> sl(static_cast<size_t>(B)), ps(static_cast<size_t>(B), 7);
    for (int b = 0; b < B; ++b) sl[static_cast<size_t>(b)] = b;
    Dev<int32_t> d_slots(q, static_cast<size_t>(B)), d_pos(q, static_cast<size_t>(B));
    d_slots.up(sl);
    d_pos.up(ps);
    Dev<uint32_t> d_ctr(q, plan.counters_needed(B));
    d_ctr.fill_bytes(0);
    auto legacy = [&](int l) {
        launch_conv1d_silu_split_strided_wide(q, d_qkvz.p, in_stride, w[l]->p, cs[l]->p, conv_stride, qb.p, kb.p, vb.p, B, qk_dim,
                                              v_dim, d_slots.p, d_pos.p);
        launch_head_l2_norm(q, qb.p, B, G.H_k, S, kEps);
        launch_head_l2_norm(q, kb.p, B, G.H_k, S, kEps);
        launch_gdn_step_qwen4_wide(q, qb.p, kb.p, vb.p, d_g.p, d_b.p, ss[l]->p, ssm_stride, d_tmp.p, B, G.H_k, G.H_v, S, G.hv_off,
                                   d_slots.p, d_pos.p, G.hf);
        launch_gated_rmsnorm_sigmoid_strided(q, d_tmp.p, d_qkvz.p, in_stride, conv_dim, nrm[l]->p, d_out.p, B, G.H_v, S, kEps);
    };
    auto fused = [&](int l) {
        gf::WideArgs a;
        a.qkvz_in = d_qkvz.p; a.in_row_stride = in_stride; a.conv_w = w[l]->p; a.conv_state = cs[l]->p;
        a.conv_slot_stride = conv_stride; a.g = d_g.p; a.beta = d_b.p; a.z_base = d_qkvz.p; a.z_row_stride = in_stride;
        a.z_col_offset = conv_dim; a.ssm_norm = nrm[l]->p; a.ssm_state = ss[l]->p; a.ssm_slot_stride = ssm_stride;
        a.norm_out = d_out.p; a.d_slots = d_slots.p; a.d_pos = d_pos.p; a.B = B; a.eps = kEps;
        a.qk_arrive = d_ctr.n ? d_ctr.p : nullptr; a.qk_arrive_count = d_ctr.n;
        with_s(S, [&](auto s_tag) { gf::launch_wide<decltype(s_tag)::value>(q, plan, a); });
    };
    auto timeit = [&](auto&& fn) {
        for (int l = 0; l < L; ++l) fn(l);
        q.wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            for (int l = 0; l < L; ++l) fn(l);
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    const double a1 = timeit(legacy), b1 = timeit(fused), b2 = timeit(fused), a2 = timeit(legacy);
    const double A = 0.5 * (a1 + a2), Bt = 0.5 * (b1 + b2);
    std::printf("bench %-9s wide  B=%2d        : legacy %8.1f us/30L  fused %8.1f us/30L  saved %6.1f us/step (%.2fx)\n",
                G.name, B, A, Bt, A - Bt, A / Bt);
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "gate";
    // M = 16: the unfused M > 8 recurrence takes its sequential kernel only with the chunked prefill GDN off (the
    // graph never sends M >= 16 to the fused step; this is kernel coverage). B70_GDN_CHUNK only acts at M >= 16.
    setenv("B70_GDN_CHUNK", "0", 1);
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}});
    std::printf("device: %s local_mem %zu\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                static_cast<size_t>(q.get_device().get_info<sycl::info::device::local_mem_size>()));
    if (what == "gate") {
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = self_checks(q);
        for (const Geo& G : kGeos) {
            for (int M = 1; M <= gf::kMaxRows; ++M) {
                for (int sg = 0; sg <= ((G.S == 128 && M <= 8) ? 1 : 0); ++sg)   // the graph passes signs for M <= 8 only
                    ok = run_chain_case(q, ChainCase{G, Mode::Plain, M, sg != 0, 0, (M % 3) == 2}) && ok;
            }
            for (int M = 1; M <= 8; ++M) ok = run_chain_case(q, ChainCase{G, Mode::Ring, M, G.S == 128, 0, (M % 2) == 1}) && ok;
            for (int M = 2; M <= 8; ++M) ok = run_chain_case(q, ChainCase{G, Mode::Dc, M, G.S == 128, 0, (M % 2) == 0}) && ok;
            ok = run_chain_case(q, ChainCase{G, Mode::Tree, 5, G.S == 128, 0, false}) && ok;
            ok = run_chain_case(q, ChainCase{G, Mode::Tree, 8, G.S == 128, 1, true}) && ok;
            ok = run_chain_case(q, ChainCase{G, Mode::Tree, 8, false, 1, false}) && ok;
            for (int B : {1, 2, 3, 4, 7, 8, 16, 32, 64}) ok = run_wide_case(q, G, B, (B % 3) == 1) && ok;
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const bool pass = ok && g_tally.bad == 0 && g_tally.max_ulp == 0;
        std::printf("GATE cases=%d failed_cases=%d total_mismatch=%lld max_ulp=%u self_checks=%s secs=%.1f => %s\n",
                    g_tally.cases, g_tally.failed_cases, g_tally.bad, g_tally.max_ulp, ok ? "ok" : "FAIL", secs,
                    pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }
    if (what == "bench") {
        const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
        for (int gi : {0, 2, 4}) {
            for (int M : {1, 2, 4, 8}) bench(q, kGeos[gi], M == 1 ? Mode::Plain : Mode::Dc, M, iters, true);
            bench(q, kGeos[gi], Mode::Plain, 1, iters, false);
        }
        for (int B : {1, 4, 8, 16, 32}) bench_wide(q, kGeos[0], B, iters / 4 > 10 ? iters / 4 : 10);
        return 0;
    }
    std::fprintf(stderr, "usage: %s [gate | bench [iters]]\n", argv[0]);
    return 2;
}
