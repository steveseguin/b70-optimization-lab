// Muse Glimmer 1.5 Wave-2O Rank #2 CPU gate: fixed-budget B=31 DDTree fill + n-gram Graft branch.
// Pure host C++20. Only project header: ../src/models/muse_glimmer_dflash_host.hpp.
// Build (from repo root, < 3 s):
//   g++ -O2 -std=c++20 -DB70_SHARED_HOST_ONLY \
//     -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders \
//     arcane/tests/test_muse_2o_ddtree_graft_cpu.cpp -o /tmp/test_muse_2o_ddtree_graft_cpu -pthread
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/muse_glimmer_dflash_host.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace df2 = b70::muse::df2;

namespace {
int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 80) std::printf("FAIL %s\n", what.c_str());
}

// Verbatim pre-Wave-2O reference of build_ddtree_from_lattice (before graft_toks/graft_len).
df2::DdTreePlan pre_w2o_build_ddtree(int32_t anchor, int n_draft, const int32_t* cand_ids,
                                     const float* scores, int tree_nodes, float tree_temp = 1.f,
                                     float tree_cut = 0.02f) {
    using df2::kVerifyTreeMaxRows;
    using df2::max_rows;
    using df2::proposals;
    using df2::topk;
    using df2::vocab;
    if (!cand_ids || !scores || n_draft < 1 || n_draft > proposals || tree_nodes < 1 || tree_nodes >= kVerifyTreeMaxRows ||
        !(tree_temp > 0.f && std::isfinite(tree_temp)) || !(tree_cut >= 0.f && tree_cut <= 1.f))
        throw std::invalid_argument("Muse DDTree: invalid lattice parameters");

    struct Node {
        int parent, depth, slot;
        int32_t token;
        double logp;
    };
    Node nodes[kVerifyTreeMaxRows], frontier[(kVerifyTreeMaxRows - 1) * topk];
    nodes[0] = {-1, 0, 0, anchor, 0.};
    int count = 1, end = 0;
    while (count <= tree_nodes) {
        const int u = count - 1;
        const auto& node = nodes[u];
        const int d = node.depth;
        if (d < n_draft) {
            const auto* ids = cand_ids + d * topk;
            const auto* row = scores + (d * topk + node.slot) * topk;
            const int begin = end;
            double peak = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < topk; ++k) {
                if (ids[k] < 0 || ids[k] >= vocab || !std::isfinite(row[k])) continue;
                int j = begin;
                while (j < end && frontier[j].token != ids[k]) ++j;
                if (j < end && row[frontier[j].slot] >= row[k]) continue;
                if (j == end) ++end;
                frontier[j] = {u, d + 1, k, ids[k], row[k]};
                peak = std::max(peak, double(row[k]));
            }
            if (end > begin) {
                double sum = 0.;
                for (int j = begin; j < end; ++j) {
                    frontier[j].logp = (frontier[j].logp - peak) / tree_temp;
                    sum += std::exp(frontier[j].logp);
                }
                const double base = node.logp - std::log(sum);
                for (int j = begin; j < end; ++j) frontier[j].logp += base;
            }
        }
        if (!end) break;
        auto* best = std::min_element(frontier, frontier + end, [](const Node& a, const Node& b) {
            if (a.logp != b.logp) return a.logp > b.logp;
            if (a.parent != b.parent) return a.parent < b.parent;
            return a.slot < b.slot;
        });
        if (std::exp(best->logp) < tree_cut) break;
        nodes[count++] = *best;
        *best = frontier[--end];
    }

    df2::DdTreePlan plan;
    plan.tokens[0] = anchor;
    auto visit = [&](auto&& self, int u, int row) -> void {
        for (int i = u + 1; i < count; ++i) {
            if (nodes[i].parent != u) continue;
            const int child = plan.n++;
            plan.parent[child] = int8_t(row);
            plan.tokens[child] = nodes[i].token;
            self(self, i, child);
        }
    };
    visit(visit, 0, 0);
    df2::finalize_tree_plan(plan);
    return plan;
}

// Canonical zero-padded copies so memcmp never reads struct padding garbage.
bool same_plan_bytes(const df2::DdTreePlan& a, const df2::DdTreePlan& b) {
    auto clean = [](const df2::DdTreePlan& p) {
        df2::DdTreePlan q{};
        q.n = p.n;
        q.is_tree = p.is_tree;
        std::memcpy(q.parent, p.parent, sizeof(q.parent));
        std::memcpy(q.depth, p.depth, sizeof(q.depth));
        std::memcpy(q.anc_mask, p.anc_mask, sizeof(q.anc_mask));
        std::memcpy(q.anc_row, p.anc_row, sizeof(q.anc_row));
        std::memcpy(q.tokens, p.tokens, sizeof(q.tokens));
        return q;
    };
    const auto ca = clean(a), cb = clean(b);
    return std::memcmp(&ca, &cb, sizeof(ca)) == 0;
}

// Lattice with topk unique token ids per depth, identical softmax logits for every parent slot at a given depth
// (so a node's cumulative probability depends only on its token sequence of slot indices).
struct Lattice {
    std::vector<int32_t> ids;
    std::vector<float> scores;
    int n_draft;
    Lattice(int nd, float r0, float r1, float rk) : n_draft(nd) {
        ids.resize(size_t(df2::proposals) * df2::topk);
        scores.resize(size_t(df2::proposals) * df2::topk * df2::topk);
        for (int d = 0; d < df2::proposals; ++d) {
            for (int k = 0; k < df2::topk; ++k) {
                ids[size_t(d * df2::topk + k)] = int32_t(1000 + d * df2::topk + k);
                const float v = (k == 0) ? r0 : (k == 1) ? r1 : rk;
                for (int s = 0; s < df2::topk; ++s)
                    scores[size_t((d * df2::topk + s) * df2::topk + k)] = v;
            }
        }
    }
    df2::DdTreePlan build(int B, float cut, const int32_t* graft = nullptr, int graft_len = 0,
                          int32_t anchor = 4242, float temp = 1.f) const {
        return df2::build_ddtree_from_lattice(anchor, n_draft, ids.data(), scores.data(), B, temp, cut, graft, graft_len);
    }
};

std::vector<int32_t> path_tokens(const df2::DdTreePlan& plan, int row) {
    std::vector<int32_t> out;
    const int d = plan.depth[row];
    for (int j = 1; j <= d; ++j) out.push_back(plan.tokens[plan.anc_row[row][j]]);
    return out;
}

bool has_path(const df2::DdTreePlan& plan, const int32_t* seq, int n) {
    for (int r = 1; r < plan.n; ++r) {
        if (plan.depth[r] != n) continue;
        bool eq = true;
        for (int j = 0; j < n; ++j) {
            if (plan.tokens[plan.anc_row[r][j + 1]] != seq[j]) { eq = false; break; }
        }
        if (eq) return true;
    }
    return false;
}

bool has_path(const df2::DdTreePlan& plan, const std::vector<int32_t>& seq) {
    return has_path(plan, seq.data(), int(seq.size()));
}

void check_plan(const df2::DdTreePlan& plan, int tree_nodes, int n_draft, const std::string& tag) {
    check(plan.n >= 1 && plan.n <= tree_nodes + 1 && plan.n <= df2::kVerifyTreeMaxRows, tag + ": plan.n bound");
    check(plan.parent[0] == -1 && plan.depth[0] == 0 && plan.anc_mask[0] == 1u, tag + ": root fields");
    check(plan.tokens[0] >= 0 && plan.tokens[0] < df2::vocab, tag + ": root token range");
    bool ok = true, anc_row_ok = true, mask_ok = true, depth_ok = true, tok_ok = true, dfs_ok = true;
    for (int i = 1; i < plan.n; ++i) {
        const int p = plan.parent[i];
        if (p < 0 || p >= i) { ok = false; continue; }
        if (plan.depth[i] != plan.depth[p] + 1 || plan.depth[i] < 1 || plan.depth[i] > n_draft || plan.depth[i] >= df2::max_rows)
            depth_ok = false;
        if (plan.anc_mask[i] != (plan.anc_mask[p] | (1u << i)) ||
            std::popcount(plan.anc_mask[i]) != int(plan.depth[i]) + 1 ||
            !(plan.anc_mask[i] & (1u << i)))
            mask_ok = false;
        if (!(plan.anc_mask[i - 1] & (1u << p))) dfs_ok = false;
        if (plan.tokens[i] < 0 || plan.tokens[i] >= df2::vocab) tok_ok = false;
        // Walk the parent chain independently and compare against anc_row.
        std::vector<int> chain;
        int cur = i, steps = 0;
        while (cur > 0 && steps < df2::kVerifyTreeMaxRows) { chain.push_back(cur); cur = plan.parent[cur]; ++steps; }
        if (cur != 0) { anc_row_ok = false; continue; }
        chain.push_back(0);
        std::reverse(chain.begin(), chain.end());
        if (int(chain.size()) != int(plan.depth[i]) + 1) anc_row_ok = false;
        for (int j = 0; j < plan.depth[i] + 1 && j < df2::max_rows; ++j)
            if (chain[j] != int(plan.anc_row[i][j])) anc_row_ok = false;
    }
    check(ok, tag + ": parent[i] in [0,i)");
    check(depth_ok, tag + ": depth bounds and recurrence");
    check(mask_ok, tag + ": anc_mask matches parent chain");
    check(anc_row_ok, tag + ": anc_row matches parent chain");
    check(dfs_ok, tag + ": DFS order parent in previous row ancestors");
    check(tok_ok, tag + ": token ids in [0, vocab)");
    bool no_dup = true;
    for (int i = 1; i < plan.n; ++i)
        for (int j = i + 1; j < plan.n; ++j)
            if (plan.parent[i] == plan.parent[j] && plan.tokens[i] == plan.tokens[j]) no_dup = false;
    check(no_dup, tag + ": no duplicate siblings");
}

// Cumulative exp(logp) of lattice nodes in plan (exact for this Lattice: all slot rows share one distribution).
std::vector<double> lattice_probs(const Lattice& lat, const df2::DdTreePlan& plan) {
    std::vector<double> prob(size_t(df2::kVerifyTreeMaxRows), -1.0);
    std::vector<double> logp(size_t(df2::kVerifyTreeMaxRows), 0.0);
    std::vector<double> log_norm(df2::proposals, 0.0);
    for (int d = 0; d < df2::proposals; ++d) {
        const float* row = lat.scores.data() + size_t(d * df2::topk) * df2::topk;
        double peak = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < df2::topk; ++k) peak = std::max(peak, double(row[k]));
        double sum = 0.0;
        for (int k = 0; k < df2::topk; ++k) sum += std::exp(double(row[k]) - peak);
        log_norm[d] = peak + std::log(sum);
    }
    prob[0] = 1.0;
    for (int i = 1; i < plan.n; ++i) {
        const int p = plan.parent[i];
        const int d = plan.depth[p];
        const float* row = lat.scores.data() + size_t(d * df2::topk) * df2::topk;
        const int32_t* ids = lat.ids.data() + d * df2::topk;
        int k = -1;
        for (int j = 0; j < df2::topk; ++j) if (ids[j] == plan.tokens[i]) { k = j; break; }
        if (k < 0 || d >= lat.n_draft || prob[p] < 0.0) continue;   // graft token, not a lattice edge
        logp[i] = logp[p] + double(row[k]) - log_norm[d];
        prob[i] = std::exp(logp[i]);
    }
    return prob;
}

std::vector<int> leaf_rows(const df2::DdTreePlan& plan) {
    std::vector<int> out;
    for (int i = 1; i < plan.n; ++i) {
        bool is_leaf = true;
        for (int j = 1; j < plan.n; ++j) if (plan.parent[j] == i) { is_leaf = false; break; }
        if (is_leaf) out.push_back(i);
    }
    return out;
}

// ---- 1. FILL: cut=0.02 stopping early vs cut=0.0 filling B=31 (plan.n == 32) -----------------------------------
void test_fill() {
    // Peaked lattice: p0 = 1/(1+15*exp(-6)) ~ 0.964, side p_k ~ 0.00239. Every non-spine path has cumulative
    // prob <= p0 * p_side ~ 0.0023 < 0.02, so only the 15 slot-0 spine nodes survive cut=0.02.
    const Lattice peaked(15, 0.0f, -6.0f, -6.0f);
    const auto cut_plan = peaked.build(31, 0.02f);
    const auto fill_plan = peaked.build(31, 0.0f);
    check_plan(cut_plan, 31, peaked.n_draft, "cut0.02");
    check_plan(fill_plan, 31, peaked.n_draft, "cut0.0");
    check(cut_plan.n < 32 && cut_plan.n == peaked.n_draft + 1, "cut=0.02 stops early along spine");
    check(fill_plan.n == 32, "cut=0.0 fills all B=31 nodes (plan.n == 32)");
    // Spine check for cut_plan: tokens are slot-0 ids at each depth.
    bool spine = cut_plan.n == peaked.n_draft + 1;
    for (int r = 1; r < cut_plan.n; ++r) if (cut_plan.tokens[r] != 1000 + (r - 1) * df2::topk) spine = false;
    check(spine, "cut=0.02 kept spine slot-0 tokens");
}

// ---- 2. find_ngram_graft -----------------------------------------------------------------------------------------
void test_find_graft() {
    const int32_t A = 77, g1 = 51, g3 = 53, g4 = 54, other4 = 99;
    auto make_hist = [](int len) {
        std::vector<int32_t> h(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) h[size_t(i)] = int32_t(10000 + i);   // unique background fillers
        return h;
    };
    // A1: exact 4-gram match beats a closer 3-gram match; max_len caps continuation.
    {
        auto h = make_hist(51);
        h[10] = g4; h[11] = g3; h[12] = g1; h[13] = A;
        h[14] = 201; h[15] = 202; h[16] = 203; h[17] = 204; h[18] = 205;
        h[30] = other4; h[31] = g3; h[32] = g1; h[33] = A;
        h[34] = 301; h[35] = 302; h[36] = 303; h[37] = 304;
        h[47] = g4; h[48] = g3; h[49] = g1; h[50] = A;
        int32_t out[16] = {};
        int n = df2::find_ngram_graft(h.data(), h.size(), A, 5, out);
        check(n == 5 && out[0] == 201 && out[1] == 202 && out[2] == 203 && out[3] == 204 && out[4] == 205,
              "graft 4-gram exact match continuation");
        n = df2::find_ngram_graft(h.data(), h.size(), A, 4, out);
        check(n == 4 && out[0] == 201 && out[3] == 204, "graft 4-gram max_len=4");
        n = df2::find_ngram_graft(h.data(), h.size(), A, 2, out);
        check(n == 2 && out[0] == 201 && out[1] == 202, "graft 4-gram max_len=2");
        // A2: break 4-gram at tail -> 3-gram falls back to most recent occurrence (pos 33).
        h[47] = 64;
        n = df2::find_ngram_graft(h.data(), h.size(), A, 4, out);
        check(n == 4 && out[0] == 301 && out[1] == 302 && out[2] == 303 && out[3] == 304,
              "graft 3-gram fallback + backward most-recent");
        // A3: break 3-gram too -> 2-gram fallback to most recent (pos 33).
        h[48] = 65;
        n = df2::find_ngram_graft(h.data(), h.size(), A, 4, out);
        check(n == 4 && out[0] == 301 && out[3] == 304, "graft 2-gram fallback + most-recent");
        n = df2::find_ngram_graft(h.data(), h.size(), A, 2, out);
        check(n == 2 && out[0] == 301 && out[1] == 302, "graft 2-gram max_len=2");
        // Miss on anchor not matching earlier pattern.
        h[49] = 66;
        n = df2::find_ngram_graft(h.data(), h.size(), A, 4, out);
        check(n == 0, "graft miss returns 0");
    }
    // No self-match against tail + <2 continuation rejected: [g1, A, g1, A] has only 1 token before tail anchor.
    {
        const int32_t h[] = {9, g1, A, g1, A};
        int32_t out[8] = {-5, -5, -5, -5, -5, -5, -5, -5};
        check(df2::find_ngram_graft(h, 5, A, 4, out) == 0, "graft no self-match / single-token continuation -> 0");
        const int32_t h2[] = {g1, A};
        check(df2::find_ngram_graft(h2, 2, A, 4, out) == 0, "graft len=2 no earlier occurrence -> 0");
        check(df2::find_ngram_graft(h2, 0, A, 4, out) == 0, "graft len=0 -> 0");
        check(df2::find_ngram_graft(nullptr, 10, A, 4, out) == 0, "graft null hist -> 0");
    }
    // Invalid token termination leaving <2 valid continuation tokens (and OOB token >= vocab).
    {
        const int32_t h_neg[] = {g1, A, 201, -1, g1, A};
        int32_t out[8] = {};
        check(df2::find_ngram_graft(h_neg, 6, A, 4, out) == 0, "graft -1 invalid leaves <2 -> 0");
        const int32_t h_oob[] = {g1, A, 201, 999999, g1, A};
        check(df2::find_ngram_graft(h_oob, 6, A, 4, out) == 0, "graft >=vocab invalid leaves <2 -> 0");
        // Invalid right at start of continuation (0 valid tokens).
        const int32_t h_neg0[] = {g1, A, -1, g1, A};
        check(df2::find_ngram_graft(h_neg0, 5, A, 4, out) == 0, "graft leading invalid continuation -> 0");
    }
}

// ---- 3. build_ddtree_from_lattice with graft_toks / graft_len ---------------------------------------------------
void test_graft_tree() {
    // 3a. Spliced into spare slots when tree not full (no overlap with spine).
    {
        const Lattice peaked(6, 0.0f, -6.0f, -6.0f);
        const auto base = peaked.build(15, 0.02f);
        check(base.n == 7, "spare-slot baseline tree has root + 6 spine");
        const int32_t graft[] = {90001, 90002, 90003, 90004};
        const auto p = peaked.build(15, 0.02f, graft, 4);
        check_plan(p, 15, peaked.n_draft, "spare-graft");
        check(has_path(p, graft, 4), "spare-slot graft chain spliced from root");
        check(p.n == base.n + 4, "spare-slot graft used 4 spare nodes without evicting");
    }
    // 3b. Full tree eviction of low-prob leaves (exp(logp) < 0.05), high-prob leaves (>= 0.05) untouched.
    {
        const Lattice lat(15, 0.0f, std::log(0.5f), std::log(0.001f));
        const auto base = lat.build(31, 0.0f);
        check(base.n == 32, "eviction baseline full B=31 (plan.n == 32)");
        const auto prob = lattice_probs(lat, base);
        const auto leaves = leaf_rows(base);
        std::vector<std::vector<int32_t>> hi_paths, lo_paths;
        for (int r : leaves) {
            if (prob[r] < 0.0) continue;
            if (prob[r] >= 0.05) hi_paths.push_back(path_tokens(base, r));
            else lo_paths.push_back(path_tokens(base, r));
        }
        check(hi_paths.size() >= 4, "eviction baseline has >=4 high-prob leaves (got " + std::to_string(hi_paths.size()) + ")");
        check(lo_paths.size() >= 4, "eviction baseline has >=4 low-prob leaves (got " + std::to_string(lo_paths.size()) + ")");
        // Rare graft tokens >= 49152 (also checks no uint16 truncation: 110176 - 65536 = 44640).
        const int32_t graft[] = {110176, 110177, 110178, 110179};
        const auto p = lat.build(31, 0.0f, graft, 4);
        check_plan(p, 31, lat.n_draft, "full-evict-graft");
        check(p.n == 32, "full-tree graft keeps 32-row budget");
        check(has_path(p, graft, 4), "rare graft tokens (110176..) spliced as a chain");
        bool hi_survive = true;
        for (const auto& s : hi_paths) if (!has_path(p, s)) hi_survive = false;
        check(hi_survive, "all high-prob leaves (exp(logp) >= 0.05) NOT evicted");
        int lo_survive = 0;
        for (const auto& s : lo_paths) if (has_path(p, s)) ++lo_survive;
        check(lo_survive < int(lo_paths.size()), "low-prob leaves (exp(logp) < 0.05) evicted for graft");
        // Rare single token presence / exact value check in plan.tokens.
        bool has_110176 = false;
        for (int i = 0; i < p.n; ++i) if (p.tokens[i] == 110176) has_110176 = true;
        check(has_110176 && !has_path(p, std::vector<int32_t>{44640}), "rare token 110176 exact int32 value preserved");
    }
    // 3c. Dedup when graft matches existing spine prefix / already-present tokens.
    {
        const Lattice peaked(6, 0.0f, -6.0f, -6.0f);
        const auto base = peaked.build(15, 0.02f);
        // Matches spine [1000, 1016] then diverges with one new token -> adds exactly 1 node, no dup 1000/1016.
        const int32_t graft_prefix[] = {1000, 1016, 99501};
        const auto p = peaked.build(15, 0.02f, graft_prefix, 3);
        check_plan(p, 15, peaked.n_draft, "dedup-prefix-graft");
        const int32_t want3[] = {1000, 1016, 99501};
        check(has_path(p, want3, 3), "graft spine-prefix spliced only after divergence");
        check(p.n == base.n + 1, "graft spine-prefix dedup added only 1 node");
        // Pure spine prefix adds nothing new.
        const int32_t only_spine[] = {1000, 1016};
        const auto p2 = peaked.build(15, 0.02f, only_spine, 2);
        check_plan(p2, 15, peaked.n_draft, "dedup-only-spine");
        check(same_plan_bytes(p2, base), "graft fully inside spine leaves plan unchanged");

        // Any-child / sibling match: 1001 is slot-1 child of root (not slot-0 spine), still deduplicated.
        const Lattice lat(15, 0.0f, std::log(0.5f), std::log(0.001f));
        const int32_t g_sib[] = {1001, 110201};
        const auto ps = lat.build(31, 0.02f, g_sib, 2);
        check_plan(ps, 31, lat.n_draft, "sibling-dedup");
        check(has_path(ps, g_sib, 2), "graft through existing non-spine child dedups first token");
        int root_1001_children = 0;
        for (int i = 1; i < ps.n; ++i) if (ps.parent[i] == 0 && ps.tokens[i] == 1001) ++root_1001_children;
        check(root_1001_children == 1, "no duplicate sibling 1001 under root");
    }
    // 3d. Short / degenerate graft inputs are ignored cleanly (graft_len < 2 or nullptr).
    {
        const Lattice peaked(6, 0.0f, -6.0f, -6.0f);
        const auto base = peaked.build(15, 0.02f);
        const int32_t one[] = {90001};
        const auto p1 = peaked.build(15, 0.02f, one, 1);
        check(same_plan_bytes(p1, base), "graft_len=1 ignored");
        const auto pnull = peaked.build(15, 0.02f, nullptr, 4);
        check(same_plan_bytes(pnull, base), "graft_toks=nullptr ignored");
        const int32_t deep[] = {90001, 90002, 90003, 90004, 90005, 90006, 90007, 90008};
        const auto pd = peaked.build(15, 0.02f, deep, 8);   // max 6 spliced, and depth <= n_draft
        check_plan(pd, 15, peaked.n_draft, "long-graft-clamp");
    }
}

void test_pre_w2o_byte_exact() {
    const Lattice peaked(15, 0.0f, -6.0f, -6.0f);
    const Lattice lat(15, 0.0f, std::log(0.5f), std::log(0.001f));
    int cases = 0;
    for (int kind = 0; kind < 2; ++kind) {
        const auto& L = kind == 0 ? peaked : lat;
        for (int nd : {3, 7, 15}) {
            for (int B : {7, 15, 31}) {
                for (float cut : {0.0f, 0.005f, 0.02f, 0.1f}) {
                    if (nd == 3 && B == 31 && cut != 0.0f) continue;   // keep sweep compact
                    const auto ref = pre_w2o_build_ddtree(4242, nd, L.ids.data(), L.scores.data(), B, 1.f, cut);
                    const auto seven = df2::build_ddtree_from_lattice(4242, nd, L.ids.data(), L.scores.data(), B, 1.f, cut);
                    const auto nine_null = df2::build_ddtree_from_lattice(4242, nd, L.ids.data(), L.scores.data(), B, 1.f, cut, nullptr, 0);
                    const bool ok = same_plan_bytes(ref, seven) && same_plan_bytes(ref, nine_null) && same_plan_bytes(seven, nine_null);
                    check(ok, "nullptr/0 graft matches pre-Wave-2O byte-for-byte kind=" + std::to_string(kind) +
                                  " nd=" + std::to_string(nd) + " B=" + std::to_string(B) + " cut=" + std::to_string(cut));
                    check_plan(nine_null, B, nd, "pre-w2o-invariants");
                    ++cases;
                }
            }
        }
    }
    std::printf("pre-Wave-2O byte-exact configurations: %d\n", cases);
}
} // namespace

int main() {
    struct Case { const char* name; void (*fn)(); } cases[] = {
        {"fill", test_fill},
        {"find_graft", test_find_graft},
        {"graft_tree", test_graft_tree},
        {"pre_w2o", test_pre_w2o_byte_exact},
    };
    for (const auto& c : cases) {
        try {
            c.fn();
        } catch (const std::exception& e) {
            check(false, std::string("exception in ") + c.name + ": " + e.what());
        } catch (...) {
            check(false, std::string("unknown exception in ") + c.name);
        }
    }
    std::printf("CPU_MUSE_2O_GRAFT %s checks=%d failures=%d\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
