// Wave-22D Stage-3 DSpark DDTree device gates (Card 4 under NEO 26.44 via test_dsv41_w22d_ddtree_gpu.py --gpu).
//  (a) launch_markov_head with alt_tok: ArgmaxExcludingPartial/Final == markov_best_excluding on the read-back
//      column rows (ties, planted equal maxima, -inf, poison), fused and unfused paths, memcmp of tok and alt.
//  (b) stage_compressed_tree_source + select_lightning_topk_tree + attend_window_tree(tree_comp_f16) +
//      commit_compressed_tree_path vs the linear per-branch rollout of every node (commit_compressed_source,
//      select_lightning_topk, attend_and_update_window): ratio {1, 2}, pos0 {0, 1, 127, 128, 2047, 2048}.
//      Every comparison is a byte memcmp (0 ULP).
// Wave-23F: --gpu includes the sibling probability gate on the selected device.
#include "xe2_dsv41_tree_attn.hpp"
#include "../src/models/deepseek41_dspark_core.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numbers>
#include <random>
#include <vector>

namespace da = b70::dsv41_attn;
namespace ds = b70::dsv41_dspark;

static int g_fail = 0;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            ++g_fail;                                                                \
            if (g_fail < 20) std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
        }                                                                            \
    } while (0)

template<class T>
struct Dev {
    sycl::queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;
    Dev(sycl::queue& qq, size_t nn) : q(&qq), p(sycl::malloc_device<T>(std::max<size_t>(nn, 1), qq)), n(nn) {
        if (!p) throw std::bad_alloc();
    }
    ~Dev() { sycl::free(p, *q); }
    void put(const std::vector<T>& h) { q->memcpy(p, h.data(), h.size() * sizeof(T)).wait(); }
    std::vector<T> get(size_t count = 0) const {
        std::vector<T> h(count ? count : n);
        q->memcpy(h.data(), p, h.size() * sizeof(T)).wait();
        return h;
    }
};

static uint16_t bf16_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return uint16_t(u >> 16);
}

// ---------------------------------------------------------------------------------------------------------------
static int test_markov_alt(sycl::queue& q) {
    constexpr int V = 3 * 1024 + 37, M = 5;
    std::mt19937 rng(22);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    int checks = 0;
    Dev<float> base(q, size_t(M) * V), col(q, size_t(M) * V), pv(q, size_t(ds::markov_argmax_chunks(V)));
    Dev<uint16_t> w1(q, size_t(V) * 256), w2(q, size_t(V) * 256);
    Dev<int32_t> tok(q, M + 1), pi(q, size_t(ds::markov_argmax_chunks(V))), alt(q, 2);
    for (int trial = 0; trial < 24; ++trial) {
        const bool zero_w = trial % 2 == 0;   // col == base exactly: planted ties survive
        std::vector<uint16_t> h1(size_t(V) * 256), h2(size_t(V) * 256);
        for (auto& x : h1) x = bf16_bits(u(rng) * 0.05f);
        for (auto& x : h2) x = zero_w ? 0 : bf16_bits(u(rng) * 0.05f);
        std::vector<float> hb(size_t(M) * V);
        for (auto& x : hb) x = std::round(u(rng) * 8.0f) * 0.25f;   // coarse grid: many natural ties
        const int kind = trial % 6;
        for (int i = 0; i < M; ++i) {
            float* r = hb.data() + size_t(i) * V;
            const int a = int(rng() % V), b = int(rng() % V), c = int(rng() % V);
            if (kind == 1) { r[a] = r[b] = 9.0f; }                                 // tied top: alt = lower index
            if (kind == 2) { r[a] = 9.0f; r[b] = r[c] = 8.5f; }                    // tied second
            if (kind == 3) { r[a] = 9.0f; r[b] = -std::numeric_limits<float>::infinity(); }
            if (kind == 4 && i == 1) r[c] = std::numeric_limits<float>::infinity();   // poison row 1 (the last, M=2)
            if (kind == 5) { r[1023] = r[1024] = r[2048] = 9.5f; }                 // chunk-boundary ties
        }
        base.put(hb);
        w1.put(h1);
        w2.put(h2);
        for (int fast = 0; fast < 2; ++fast) {
            q.memset(alt.p, 0x7f, 2 * sizeof(int32_t)).wait();
            ds::MarkovDeviceArgs a;
            a.anchor = int32_t(rng() % V);
            a.M = kind == 4 ? 2 : M;   // a poisoned row ends the chain: no later row indexes w1 by it
            a.V = V;
            a.base = base.p;
            a.w1 = w1.p;
            a.w2 = w2.p;
            a.col = col.p;
            a.tok = tok.p;
            a.part_val = pv.p;
            a.part_idx = pi.p;
            a.alt_tok = alt.p;
            ds::launch_markov_head(q, a, fast != 0).wait();
            const auto hc = col.get();
            const auto ht = tok.get();
            const auto ha = alt.get();
            for (int i = 0; i < a.M; ++i) {
                const float* r = hc.data() + size_t(i) * V;
                bool poison = false;
                for (int v = 0; v < V; ++v) poison = poison || !(r[v] < std::numeric_limits<float>::infinity());
                const int32_t top = poison ? ds::kInvalidProposal : ds::markov_best_excluding(r, V, -1);
                int32_t want_tok;
                std::memcpy(&want_tok, &top, 4);
                if (!poison) CHECK(ht[size_t(i) + 1] == want_tok);
                if (i < ds::kTreeBranchDepths) {
                    const int32_t want = poison ? ds::kInvalidProposal : ds::markov_best_excluding(r, V, ht[size_t(i) + 1]);
                    CHECK(std::memcmp(&ha[size_t(i)], &want, 4) == 0);
                    ++checks;
                }
            }
        }
    }
    // alt_tok == nullptr launches nothing extra: alt buffer untouched.
    {
        q.memset(alt.p, 0x5a, 2 * sizeof(int32_t)).wait();
        ds::MarkovDeviceArgs a;
        a.anchor = 1;
        a.M = 2;
        a.V = V;
        a.base = base.p;
        a.w1 = w1.p;
        a.w2 = w2.p;
        a.col = col.p;
        a.tok = tok.p;
        a.part_val = pv.p;
        a.part_idx = pi.p;
        ds::launch_markov_head(q, a, true).wait();
        const auto ha = alt.get();
        CHECK(ha[0] == 0x5a5a5a5a && ha[1] == 0x5a5a5a5a);
    }
    return checks;
}

// ---------------------------------------------------------------------------------------------------------------
static void test_markov_alt_prob(sycl::queue& q) {
    namespace md = ds::detail;
    // A partial last chunk and more chunks than lanes exercise both reductions.
    constexpr int V = ds::kSubGroup * md::kArgmaxChunk + 37;
    const int chunks = ds::markov_argmax_chunks(V);
    const size_t groups = (chunks + md::kRowsPerWg - 1) / md::kRowsPerWg;
    Dev<float> col(q, V), pv(q, chunks), part_sum(q, chunks), d_alt_prob(q, 1);
    Dev<int32_t> tok(q, 2), pi(q, chunks), best_id(q, 1);
    std::vector<float> row(V);
    int checks = 0;
    auto check = [&](const char* label, int32_t top) {
        int32_t want_id;
        float want_prob;
        ds::markov_top2_probs(row.data(), V, top, &want_id, nullptr, &want_prob);
        col.put(row);
        tok.put({ds::kInvalidProposal, top});
        best_id.put({-99});
        d_alt_prob.put({-1.0f});
        q.parallel_for(sycl::nd_range<1>{groups * md::kWg, size_t(md::kWg)},
                       md::ArgmaxExcludingPartial{{}, col.p, tok.p, pv.p, pi.p, part_sum.p, V, 0, chunks});
        q.parallel_for(sycl::nd_range<1>{size_t(ds::kSubGroup), size_t(ds::kSubGroup)},
                       md::ArgmaxExcludingFinal{{}, pv.p, pi.p, best_id.p, part_sum.p, col.p, tok.p,
                                                d_alt_prob.p, chunks, 0, V}).wait_and_throw();
        const int32_t got_id = best_id.get()[0];
        const float got_prob = d_alt_prob.get()[0];
        const bool exact = got_id == want_id && std::memcmp(&got_prob, &want_prob, sizeof(float)) == 0;
        if (!exact)
            std::fprintf(stderr, "alt_prob %s got=(%d,%a) expected=(%d,%a)\n",
                         label, got_id, got_prob, want_id, want_prob);
        CHECK(exact);
        ++checks;
    };

    // Logit gaps near multiples of ln(2) give simple binary softmax weights.
    constexpr float ln2 = std::numbers::ln2_v<float>;
    std::fill(row.begin(), row.end(), -85.0f);
    row[0] = 0.0f;
    row[1] = -ln2;
    row[1024] = -2 * ln2;
    row.back() = -3 * ln2;
    check("normal", 0);
    row[1023] = row[1024] = row.back() = 0.0f;
    check("tie", V - 1);
    std::fill(row.begin(), row.end(), -85.0f);
    row[1023] = 0.0f;
    row[1024] = -8 * ln2;
    check("sharp", 1023);
    std::fill(row.begin(), row.end(), 0.0f);
    check("flat", V - 1);
    std::fill(row.begin(), row.end(), -85.0f);
    row[0] = 85.0f;
    check("large_magnitude", 0);
    // Supply a valid exclusion so the sibling scan itself has to detect poison.
    row.back() = std::numeric_limits<float>::quiet_NaN();
    check("nan_tail", 0);
    row.back() = -85.0f;
    row[0] = std::numeric_limits<float>::infinity();
    check("inf_excluded", 0);
    std::printf("GPU markov_alt_prob checks=%d failures=%d\n", checks, g_fail);
}

// ---------------------------------------------------------------------------------------------------------------
struct Counts {
    long cases = 0, nodes = 0, comp_rows = 0, topk = 0, blocks = 0, attn = 0, commits = 0, immutable = 0;
};

static void test_tree_comp(sycl::queue& q, Counts& c) {
    using namespace da;
    const std::vector<std::vector<int>> trees = {
        {-1},
        {-1, 0, 1, 2, 3, 4},          // chain6
        {-1, 0, 0, 1, 1, 3},          // dspark: siblings at depths 1 and 2
        {-1, 0, 1, 1, 2, 4},          // confidence-gated: sibling at depth 2 only
        {-1, 0, 0, 1, 2, 3},          // sibling at depth 1 only
        {-1, 0, 0, 0, 1, 2},          // wide
        {-1, 0, 0, 1, 1, 2, 3, 5},    // M = 8
    };
    const int pos_list[] = {0, 1, 127, 128, 2047, 2048};
    constexpr int kMaxCtx = 2048 + 16;
    std::mt19937 rng(2205);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    auto rnd = [&](size_t n, float s) {
        std::vector<float> v(n);
        for (auto& x : v) x = u(rng) * s;
        return v;
    };
    auto rnd_h = [&](size_t n) {
        std::vector<sycl::half> v(n);
        for (auto& x : v) x = sycl::half(u(rng));
        return v;
    };
    // Weights: norms, a row-invariant idx-K projection [128 x 512].
    Dev<float> comp_norm(q, kHeadDim), ik_norm(q, kIdxDim), wik(q, size_t(kIdxDim) * kHeadDim), sinks(q, kHeads);
    comp_norm.put(rnd(kHeadDim, 1.0f));
    ik_norm.put(rnd(kIdxDim, 1.0f));
    wik.put(rnd(size_t(kIdxDim) * kHeadDim, 0.05f));
    sinks.put(rnd(kHeads, 1.0f));
    const float* W = wik.p;
    auto launch_idx_k = [&](const float* x, float* y, int rows) {
        detail::elements(q, size_t(rows) * kIdxDim, [=](size_t i) {
            const size_t r = i / kIdxDim, j = i % kIdxDim;
            float s = 0;
            for (int e = 0; e < kHeadDim; ++e) s += W[j * kHeadDim + e] * x[r * kHeadDim + e];
            y[i] = s;
        });
    };
    const size_t sel_cap = select_scratch_floats_needed(kMaxTreeM) + 4096;
    Dev<float> sel_s(q, sel_cap);
    Dev<int32_t> sel_i(q, sel_cap);
    for (int ratio = 1; ratio <= 2; ++ratio) {
        for (int pos0 : pos_list) {
            CompressedSourceCache cache, lin, com;
            cache.init(q, ratio, kMaxCtx);
            lin.init(q, ratio, kMaxCtx);
            com.init(q, ratio, kMaxCtx);
            const size_t rows_h = size_t(cache.max_rows) * kCompRowHalfs;
            {
                auto h = rnd_h(rows_h);
                q.memcpy(cache.rows_f16, h.data(), rows_h * sizeof(sycl::half)).wait();
                if (ratio == 2) {
                    auto pk = rnd(kHeadDim, 1.0f), pg = rnd(kHeadDim, 2.0f);
                    q.memcpy(cache.pending_kv, pk.data(), kHeadDim * 4).wait();
                    q.memcpy(cache.pending_gate, pg.data(), kHeadDim * 4).wait();
                }
            }
            Dev<sycl::half> ring(q, size_t(kSwa) * kHeadDim), ring_lin(q, size_t(kSwa) * kHeadDim);
            ring.put(rnd_h(size_t(kSwa) * kHeadDim));
            for (const auto& parents : trees) {
                const int M = int(parents.size());
                const auto tree = make_tree_mask(parents.data(), M);
                const size_t qn = size_t(M) * kHeads * kHeadDim;
                Dev<float> skv(q, size_t(M) * kHeadDim), sgate(q, size_t(M) * kHeadDim), iq(q, size_t(M) * kIdxHeads * kIdxDim),
                    iw(q, size_t(M) * kIdxHeads), qrot(q, qn), kvrot(q, size_t(M) * kHeadDim), out(q, qn);
                skv.put(rnd(size_t(M) * kHeadDim, 1.0f));
                sgate.put(rnd(size_t(M) * kHeadDim, 2.0f));
                iq.put(rnd(size_t(M) * kIdxHeads * kIdxDim, 0.5f));
                iw.put(rnd(size_t(M) * kIdxHeads, 0.5f));
                qrot.put(rnd(qn, 0.2f));
                kvrot.put(rnd(size_t(M) * kHeadDim, 1.0f));
                Dev<float> sc(q, size_t(M) * kHeadDim), sik(q, size_t(M) * kIdxDim);
                Dev<int32_t> spos(q, M);
                Dev<sycl::half> tcomp(q, size_t(M) * kCompRowHalfs), win(q, size_t(M) * kHeadDim);
                set_tree_positions(q, spos.p, pos0, tree);
                const auto h_pos = spos.get();
                for (int m = 0; m < M; ++m) CHECK(h_pos[size_t(m)] == pos0 + int(tree.depth[m]));
                std::vector<uint16_t> pre(rows_h), post(rows_h);
                std::vector<float> pre_p(2 * kHeadDim), post_p(2 * kHeadDim);
                q.memcpy(pre.data(), cache.rows_f16, rows_h * 2).wait();
                if (ratio == 2) q.memcpy(pre_p.data(), cache.pending_kv, 2 * kHeadDim * 4).wait();
                stage_compressed_tree_source(q, cache, skv.p, sgate.p, comp_norm.p, ik_norm.p, pos0, tree, 1e-6f,
                                             sc.p, sik.p, spos.p, launch_idx_k, tcomp.p);
                // Tree Lightning: blocks + rows, then a restricted pass over the picked blocks.
                const int end = pos0 + tree_max_depth(tree) + 1, n_comp = end / ratio;
                const int blocks_n = std::max(1, (n_comp + kCandBlockSize - 1) / kCandBlockSize);
                Dev<int32_t> cand(q, size_t(M) * std::min(blocks_n, kCandTopKBlocks)), topk(q, size_t(M) * kTopK),
                    topk_r(q, size_t(M) * kTopK);
                int kb = 0, kr = 0, kb2 = 0, kr2 = 0;
                select_lightning_topk_tree(q, cache.rows_f16, tcomp.p, iq.p, iw.p, pos0, tree, ratio, true, nullptr, 0,
                                           cand.p, kb, topk.p, kr, sel_s.p, sel_cap, sel_i.p, sel_cap);
                if (kb > 0)
                    select_lightning_topk_tree(q, cache.rows_f16, tcomp.p, iq.p, iw.p, pos0, tree, ratio, false, cand.p, kb,
                                               nullptr, kb2, topk_r.p, kr2, sel_s.p, sel_cap, sel_i.p, sel_cap);
                const RawWindowCache rc{ring.p, size_t(kSwa) * kHeadDim * sizeof(sycl::half)};
                attend_window_tree(q, rc, qrot.p, kvrot.p, sinks.p, cache.rows_f16, kr ? topk.p : nullptr, kr, pos0, tree,
                                   ratio, win.p, out.p, kTreeFuseDeropeMaxM, tcomp.p);
                q.wait();
                q.memcpy(post.data(), cache.rows_f16, rows_h * 2).wait();
                if (ratio == 2) q.memcpy(post_p.data(), cache.pending_kv, 2 * kHeadDim * 4).wait();
                CHECK(pre == post && pre_p == post_p);
                ++c.immutable;
                const auto h_tc = tcomp.get();
                const auto h_cand = cand.get();
                const auto h_topk = topk.get();
                const auto h_topkr = topk_r.get();
                const auto h_out = out.get();
                ++c.cases;
                for (int m = 0; m < M; ++m) {
                    int path[kMaxTreeM];
                    const int L = tree_path(tree, m, path);
                    const int d = L - 1, vis = (pos0 + d + 1) / ratio, base_comp = pos0 / ratio;
                    // Linear rollout of root -> m from the same committed state.
                    q.memcpy(lin.rows_f16, cache.rows_f16, rows_h * 2);
                    if (ratio == 2) q.memcpy(lin.pending_kv, cache.pending_kv, 2 * kHeadDim * 4);
                    q.memcpy(ring_lin.p, ring.p, size_t(kSwa) * kHeadDim * 2);
                    const size_t bqn = size_t(L) * kHeads * kHeadDim;
                    Dev<float> bkv(q, size_t(L) * kHeadDim), bgate(q, size_t(L) * kHeadDim), biq(q, size_t(L) * kIdxHeads * kIdxDim),
                        biw(q, size_t(L) * kIdxHeads), bq(q, bqn), bkr(q, size_t(L) * kHeadDim), bout(q, bqn);
                    for (int k = 0; k < L; ++k) {
                        const int n = path[k];
                        q.memcpy(bkv.p + size_t(k) * kHeadDim, skv.p + size_t(n) * kHeadDim, kHeadDim * 4);
                        q.memcpy(bgate.p + size_t(k) * kHeadDim, sgate.p + size_t(n) * kHeadDim, kHeadDim * 4);
                        q.memcpy(biq.p + size_t(k) * kIdxHeads * kIdxDim, iq.p + size_t(n) * kIdxHeads * kIdxDim,
                                 size_t(kIdxHeads) * kIdxDim * 4);
                        q.memcpy(biw.p + size_t(k) * kIdxHeads, iw.p + size_t(n) * kIdxHeads, kIdxHeads * 4);
                        q.memcpy(bq.p + size_t(k) * kHeads * kHeadDim, qrot.p + size_t(n) * kHeads * kHeadDim,
                                 size_t(kHeads) * kHeadDim * 4);
                        q.memcpy(bkr.p + size_t(k) * kHeadDim, kvrot.p + size_t(n) * kHeadDim, kHeadDim * 4);
                    }
                    Dev<float> lsc(q, size_t(L) * kHeadDim), lik(q, size_t(L) * kIdxDim);
                    Dev<int32_t> lpos(q, L);
                    const auto range = commit_compressed_source(q, lin, bkv.p, bgate.p, comp_norm.p, ik_norm.p, pos0, L,
                                                                1e-6f, lsc.p, lik.p, lpos.p, launch_idx_k);
                    // (1) completed rows: tree-staged row of the completing ancestor == linear committed row.
                    std::vector<uint16_t> lrows(rows_h);
                    q.memcpy(lrows.data(), lin.rows_f16, rows_h * 2).wait();
                    for (int id = base_comp; id < vis; ++id) {
                        const int u = path[id * ratio + ratio - 1 - pos0];
                        CHECK(std::memcmp(&h_tc[size_t(u) * kCompRowHalfs], &lrows[size_t(id) * kCompRowHalfs],
                                          kCompRowHalfs * 2) == 0);
                        ++c.comp_rows;
                    }
                    CHECK(range.first_row == base_comp && range.first_row + range.num_rows == vis);
                    // (2) Lightning: visible prefix of node m == visible prefix of the rollout's last query.
                    const int l_n_comp = (pos0 + L) / ratio;
                    const int l_blocks = std::max(1, (l_n_comp + kCandBlockSize - 1) / kCandBlockSize);
                    Dev<int32_t> lcand(q, size_t(L) * std::min(l_blocks, kCandTopKBlocks)), ltopk(q, size_t(L) * kTopK),
                        ltopk_r(q, size_t(L) * kTopK);
                    int lkb = 0, lkr = 0, lkb2 = 0, lkr2 = 0;
                    select_lightning_topk(q, lin.rows_f16, biq.p, biw.p, pos0, L, ratio, true, nullptr, 0, lcand.p, lkb,
                                          ltopk.p, lkr, sel_s.p, sel_cap, sel_i.p, sel_cap);
                    auto visible_prefix = [](const int32_t* list, int n, int limit) {
                        std::vector<int32_t> v;
                        for (int i = 0; i < n; ++i)
                            if (list[i] >= 0 && list[i] < limit) v.push_back(list[i]);
                        return v;
                    };
                    if (vis > 0) {
                        const auto lt = ltopk.get();
                        const auto lc = lcand.get();
                        const int vis_blk = (vis - 1) / kCandBlockSize + 1;
                        CHECK(visible_prefix(&h_topk[size_t(m) * kr], kr, vis) ==
                              visible_prefix(&lt[size_t(d) * lkr], lkr, vis));
                        CHECK(visible_prefix(&h_cand[size_t(m) * kb], kb, vis_blk) ==
                              visible_prefix(&lc[size_t(d) * lkb], lkb, vis_blk));
                        ++c.topk;
                        ++c.blocks;
                        // Restricted pass on the same per-node block list.
                        Dev<int32_t> lin_cand_in(q, size_t(L) * kb);
                        for (int k = 0; k < L; ++k)
                            q.memcpy(lin_cand_in.p + size_t(k) * kb, cand.p + size_t(path[k]) * kb, size_t(kb) * 4);
                        select_lightning_topk(q, lin.rows_f16, biq.p, biw.p, pos0, L, ratio, false, lin_cand_in.p, kb,
                                              nullptr, lkb2, ltopk_r.p, lkr2, sel_s.p, sel_cap, sel_i.p, sel_cap);
                        const auto ltr = ltopk_r.get();
                        CHECK(visible_prefix(&h_topkr[size_t(m) * kr2], kr2, vis) ==
                              visible_prefix(&ltr[size_t(d) * lkr2], lkr2, vis));
                        ++c.topk;
                    }
                    // (3) attention output of node m == last row of the rollout (memcmp).
                    RawWindowCache lrc{ring_lin.p, size_t(kSwa) * kHeadDim * sizeof(sycl::half)};
                    Dev<sycl::half> lwin(q, (size_t(kSwa) + L) * kHeadDim);
                    attend_and_update_window(q, lrc, bq.p, bkr.p, sinks.p, lin.rows_f16, lkr ? ltopk.p : nullptr, lkr, pos0,
                                             L, ratio, lwin.p, bout.p);
                    const auto lo = bout.get();
                    CHECK(std::memcmp(&h_out[size_t(m) * kHeads * kHeadDim], &lo[size_t(d) * kHeads * kHeadDim],
                                      size_t(kHeads) * kHeadDim * 4) == 0);
                    ++c.attn;
                    // (4) commit the accepted path root -> m: rows + pending == the linear commit.
                    q.memcpy(com.rows_f16, cache.rows_f16, rows_h * 2);
                    if (ratio == 2) q.memcpy(com.pending_kv, cache.pending_kv, 2 * kHeadDim * 4);
                    const auto cr = commit_compressed_tree_path(q, com, tcomp.p, skv.p, sgate.p, tree, path, L, pos0);
                    q.wait();
                    CHECK(cr.first_row == range.first_row && cr.num_rows == range.num_rows);
                    std::vector<uint16_t> crow(rows_h);
                    q.memcpy(crow.data(), com.rows_f16, rows_h * 2).wait();
                    CHECK(std::memcmp(crow.data(), lrows.data(), rows_h * 2) == 0);
                    if (ratio == 2) {
                        std::vector<float> cp(2 * kHeadDim), lp(2 * kHeadDim);
                        q.memcpy(cp.data(), com.pending_kv, 2 * kHeadDim * 4);
                        q.memcpy(lp.data(), lin.pending_kv, 2 * kHeadDim * 4).wait();
                        CHECK(std::memcmp(cp.data(), lp.data(), 2 * kHeadDim * 4) == 0);
                    }
                    ++c.commits;
                    ++c.nodes;
                }
            }
            cache.free(q);
            lin.free(q);
            com.free(q);
        }
    }
}

int main(int argc, char** argv) {
    bool gpu = false;
    for (int i = 1; i < argc; ++i) gpu = gpu || std::strcmp(argv[i], "--gpu") == 0;
    if (!gpu) {
        std::printf("usage: %s --gpu\n", argv[0]);
        return 2;
    }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const auto dev = q.get_device();
    std::printf("device %s\n", dev.get_info<sycl::info::device::name>().c_str());
    if (dev.has(sycl::aspect::ext_intel_pci_address))
        std::printf("Card PCI %s\n", dev.get_info<sycl::ext::intel::info::device::pci_address>().c_str());
    test_markov_alt_prob(q);
    const int alt_checks = test_markov_alt(q);
    std::printf("GPU markov_alt checks=%d failures=%d\n", alt_checks, g_fail);
    Counts c;
    test_tree_comp(q, c);
    std::printf("GPU tree_comp cases=%ld nodes=%ld comp_rows=%ld topk=%ld blocks=%ld attn=%ld commits=%ld immutable=%ld "
                "failures=%d\n",
                c.cases, c.nodes, c.comp_rows, c.topk, c.blocks, c.attn, c.commits, c.immutable, g_fail);
    return g_fail ? 1 : 0;
}
