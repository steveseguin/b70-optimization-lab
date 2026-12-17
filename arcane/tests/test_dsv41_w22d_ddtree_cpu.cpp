// Wave-22D Track A: DSpark DDTree host gates (B70_SHARED_HOST_ONLY, ASan/UBSan via the .py runner).
//  (a) EngramHistoryState::push_tree row m == last row of push_batch(root -> m path); commit_tree_path of any
//      root-anchored path leaves the history bit-identical to push_batch of only that path (incl. DEAD tokens).
//  (b) build_dspark_tree -> Dsv41TreeMask valid; tree_branch <= 1 (or no usable sibling) is exactly the chain.
//  (c) walk_dspark_tree (greedy and seeded sampling) == independent linear rollout of every root -> leaf branch.
//  (d) commit index selection: tree_path_valid + tree_pack_path + a host mirror of Dsv41TreeCommitKernel give the
//      same ring rows as a linear rollout writing only the accepted path.
#include "../src/models/deepseek41_engram.hpp"
#include "../src/models/deepseek41_dspark_core.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace eg = b70::dsv41_engram;
namespace ds = b70::dsv41_dspark;
namespace da = b70::dsv41_attn;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static eg::EngramMetadata make_metadata() {
    eg::EngramMetadata p;
    p.layers = {1, 14};
    p.pad_token_id = 2;
    p.token_map.resize(eg::kRaw);
    std::mt19937_64 rng(0x22d);
    for (uint32_t i = 0; i < eg::kRaw; ++i)
        p.token_map[i] = int32_t(i < eg::kCompressed ? i : rng() % eg::kCompressed);
    for (auto& m : p.mult) m = (rng() % ((uint64_t(INT64_MAX) / eg::kCompressed) / 2)) | 1;
    auto prime = [](uint64_t n) {
        for (uint64_t d = 3; d * d <= n; d += 2)
            if (n % d == 0) return false;
        return true;
    };
    uint64_t next = eg::kVocab + 1, sum = 0;
    for (size_t i = 0; i < p.primes.size(); ++i) {
        while (!prime(next)) next += 2;
        p.primes[i] = next;
        p.offsets[i] = sum;
        sum += next;
        next += 2;
    }
    p.validate();
    return p;
}

// Random tree: parent_idx[0] = -1, parent_idx[m] uniform in [0, m).
static std::vector<int8_t> random_parents(std::mt19937& rng, int M, int shape) {
    std::vector<int8_t> p(static_cast<size_t>(M));
    p[0] = -1;
    for (int m = 1; m < M; ++m) {
        if (shape == 0) p[size_t(m)] = int8_t(m - 1);                       // chain
        else if (shape == 1) p[size_t(m)] = 0;                              // star
        else p[size_t(m)] = int8_t(std::uniform_int_distribution<int>(0, m - 1)(rng));
    }
    return p;
}

static std::vector<int> path_to(const std::vector<int8_t>& parent, int node) {
    std::vector<int> p;
    for (int a = node; a >= 0; a = parent[size_t(a)]) p.insert(p.begin(), a);
    return p;
}

static int32_t random_token(std::mt19937& rng) {
    // Mostly mapped text tokens, a few DEAD ids (>= kRaw map to -1) to exercise the history break.
    if (std::uniform_int_distribution<int>(0, 9)(rng) == 0)
        return int32_t(eg::kRaw + std::uniform_int_distribution<uint32_t>(0, 100)(rng));
    return int32_t(std::uniform_int_distribution<uint32_t>(0, eg::kRaw - 1)(rng));
}

static int test_engram(const eg::EngramMetadata& meta) {
    std::mt19937 rng(7);
    int trees = 0;
    constexpr size_t W = eg::kModules * eg::kCols;
    for (int it = 0; it < 64; ++it) {
        const int M = 1 + it % 8, shape = it % 3;
        const size_t hist_len = size_t(std::uniform_int_distribution<int>(0, 6)(rng));
        std::vector<int32_t> hist(hist_len), tok(static_cast<size_t>(M));
        for (auto& t : hist) t = random_token(rng);
        for (auto& t : tok) t = random_token(rng);
        const auto parent = random_parents(rng, M, shape);
        eg::EngramHistoryState base(meta);
        std::vector<int32_t> rows, tree_rows;
        base.push_batch(hist.data(), nullptr, hist.size(), rows);
        eg::EngramHistoryState tree_state = base;
        tree_state.push_tree(tok.data(), parent.data(), size_t(M), tree_rows);
        CHECK(tree_state.tree_pending() && tree_state.commit_pos() == hist_len);
        for (int m = 0; m < M; ++m) {
            const auto path = path_to(parent, m);
            std::vector<int32_t> ptok;
            for (int n : path) ptok.push_back(tok[size_t(n)]);
            eg::EngramHistoryState lin = base;
            lin.push_batch(ptok.data(), nullptr, ptok.size(), rows);
            CHECK(std::equal(tree_rows.begin() + ptrdiff_t(size_t(m) * W), tree_rows.begin() + ptrdiff_t(size_t(m + 1) * W),
                             rows.end() - ptrdiff_t(W)));
            // Accept every prefix of this path: history and every following push must match the linear state.
            for (size_t n_acc = 1; n_acc <= path.size(); ++n_acc) {
                eg::EngramHistoryState acc = tree_state, ref = base;
                acc.commit_tree_path(path.data(), n_acc);
                ref.push_batch(ptok.data(), nullptr, n_acc, rows);
                CHECK(!acc.tree_pending() && acc.commit_pos() == ref.commit_pos());
                for (size_t pos = 0; pos < ref.commit_pos(); ++pos) CHECK(acc.valid(pos) == ref.valid(pos));
                std::vector<int32_t> next(3), ra, rb;
                for (auto& t : next) t = random_token(rng);
                acc.push_batch(next.data(), nullptr, next.size(), ra);
                ref.push_batch(next.data(), nullptr, next.size(), rb);
                CHECK(ra == rb);
            }
        }
        // A non-path, a second commit, a rewind-dropped tree and bad parents all fail closed.
        if (M >= 3 && parent[2] == 0) {
            const int bad[2] = {0, 2};
            eg::EngramHistoryState t2 = tree_state;
            bool threw = false;
            try { const int np[2] = {1, 2}; t2.commit_tree_path(np, 2); } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
            t2.commit_tree_path(bad, 2);
            threw = false;
            try { t2.commit_tree_path(bad, 1); } catch (const std::logic_error&) { threw = true; }
            CHECK(threw);
        }
        {
            eg::EngramHistoryState t3 = tree_state;
            t3.rewind_to(t3.commit_pos());
            CHECK(!t3.tree_pending());
            bool threw = false;
            const int root = 0;
            try { t3.commit_tree_path(&root, 1); } catch (const std::logic_error&) { threw = true; }
            CHECK(threw);
        }
        ++trees;
    }
    {
        eg::EngramHistoryState s(meta);
        std::vector<int32_t> rows;
        const int32_t t[2] = {5, 6};
        const int8_t bad[2] = {-1, 1};
        bool threw = false;
        try { s.push_tree(t, bad, 2, rows); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
    return trees;
}

// A deterministic "target": next token after a prefix (greedy), or a distribution sampled with an RNG.
static int32_t target_greedy(const std::vector<int32_t>& prefix, int vocab) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int32_t t : prefix) h = (h ^ uint64_t(t)) * 0x100000001b3ULL;
    return int32_t((h >> 17) % uint64_t(vocab));
}
static int32_t target_sample(const std::vector<int32_t>& prefix, std::mt19937& rng, int vocab) {
    const int32_t g = target_greedy(prefix, vocab);
    const int r = std::uniform_int_distribution<int>(0, 3)(rng);
    return r == 0 ? (g + 1) % vocab : g;   // 25% off the greedy token
}

static int test_tree_walk() {
    constexpr int V = 11;   // tiny vocabulary: frequent hits, misses and sibling matches
    std::mt19937 rng(22);
    int trees = 0;
    for (int it = 0; it < 400; ++it) {
        const int cap = 1 + it % 7, branch = 1 + (it / 7) % 2;
        const int n_chain = std::uniform_int_distribution<int>(0, cap)(rng);
        const int32_t anchor = std::uniform_int_distribution<int>(0, V - 1)(rng);
        std::vector<int32_t> prefix0 = {std::uniform_int_distribution<int>(0, V - 1)(rng), anchor};
        // Drafts: mostly the greedy chain, sometimes wrong; siblings: a different token, sometimes the greedy one.
        std::vector<int32_t> chain(static_cast<size_t>(n_chain)), alt(ds::kTreeBranchDepths, ds::kInvalidProposal);
        std::vector<int32_t> pre = prefix0;
        for (int i = 0; i < n_chain; ++i) {
            const int32_t g = target_greedy(pre, V);
            chain[size_t(i)] = std::uniform_int_distribution<int>(0, 2)(rng) ? g : (g + 2) % V;
            if (i < ds::kTreeBranchDepths) {
                const int k = std::uniform_int_distribution<int>(0, 3)(rng);
                alt[size_t(i)] = k == 0 ? ds::kInvalidProposal : k == 1 ? chain[size_t(i)] : k == 2 ? g : (g + 1) % V;
            }
            pre.push_back(chain[size_t(i)]);
        }
        const auto t = ds::build_dspark_tree(anchor, chain.data(), n_chain, alt.data(), ds::kTreeBranchDepths, cap, branch, V);
        CHECK(t.M >= 1 && t.M <= std::min(da::kMaxTreeM, cap + 1));
        const da::Dsv41TreeMask mask = t.mask();
        CHECK(da::tree_mask_valid(mask));
        if (branch <= 1) {
            CHECK(t.is_chain() && t.M == 1 + std::min(n_chain, cap));
            for (int m = 1; m < t.M; ++m) CHECK(t.tok[m] == chain[size_t(m - 1)]);
        }
        // Siblings never duplicate their spine node's token (unique child match).
        for (int u = 0; u < t.M; ++u)
            for (int a = u + 1; a < t.M; ++a)
                for (int b = a + 1; b < t.M; ++b)
                    if (t.parent_idx[a] == u && t.parent_idx[b] == u) CHECK(t.tok[a] != t.tok[b]);
        auto node_prefix = [&](int u) {
            std::vector<int32_t> p = {prefix0[0]};
            int path[da::kMaxTreeM];
            const int n = da::tree_path(mask, u, path);
            for (int k = 0; k < n; ++k) p.push_back(t.tok[path[k]]);
            return p;
        };
        for (int mode = 0; mode < 2; ++mode) {
            const uint32_t seed = uint32_t(it * 31 + mode);
            const int32_t stop_tok = (it % 5 == 0) ? 3 : -100;
            auto is_stop = [&](int32_t x) { return x == stop_tok; };
            std::mt19937 walk_rng(seed);
            int nodes[da::kMaxTreeM];
            int32_t out[da::kMaxTreeM];
            const int n_acc = ds::walk_dspark_tree(
                t, [&](int u) { auto p = node_prefix(u); return mode ? target_sample(p, walk_rng, V) : target_greedy(p, V); },
                is_stop, nodes, out);
            CHECK(n_acc >= 1 && da::tree_path_valid(mask, nodes, n_acc));
            // Independent linear rollout of the accepted path: verify [anchor, path drafts] row by row with the same
            // seed, accepting while the pick matches the next draft (decode_step_mtp's rule).
            std::vector<int32_t> lin_tokens = {anchor};
            for (int k = 1; k < n_acc; ++k) lin_tokens.push_back(t.tok[nodes[k]]);
            // Extend with the path's continuation in the tree (if any) so the linear verify sees the same next draft.
            std::mt19937 lin_rng(seed);
            std::vector<int32_t> p = {prefix0[0], anchor}, lin_out;
            int acc = 0;
            for (int row = 0;; ++row) {
                const int32_t pick = mode ? target_sample(p, lin_rng, V) : target_greedy(p, V);
                lin_out.push_back(pick);
                if (row + 1 >= int(lin_tokens.size()) || is_stop(pick) || pick != lin_tokens[size_t(row) + 1]) break;
                ++acc;
                p.push_back(lin_tokens[size_t(row) + 1]);
            }
            CHECK(acc + 1 == n_acc);
            CHECK(std::equal(lin_out.begin(), lin_out.end(), out));
            // Every root -> leaf branch, verified linearly (greedy), accepts no more than the tree walk.
            if (!mode) {
                for (int leaf = 0; leaf < t.M; ++leaf) {
                    bool is_leaf = true;
                    for (int v = leaf + 1; v < t.M; ++v) is_leaf = is_leaf && t.parent_idx[v] != leaf;
                    if (!is_leaf) continue;
                    int path[da::kMaxTreeM];
                    const int n = da::tree_path(mask, leaf, path);
                    std::vector<int32_t> q = {prefix0[0], anchor};
                    int a = 0;
                    for (int k = 1; k < n; ++k) {
                        const int32_t g = target_greedy(q, V);
                        if (is_stop(g) || g != t.tok[path[k]]) break;
                        ++a;
                        q.push_back(t.tok[path[k]]);
                    }
                    CHECK(a + 1 <= n_acc);
                }
            }
            // (d) ring commit: host mirror of Dsv41TreeCommitKernel vs a linear write of the accepted path's rows.
            constexpr int D = 4, S = da::kSwa;
            const int pos0 = std::uniform_int_distribution<int>(0, 1000)(rng);
            std::vector<uint16_t> scratch(size_t(t.M) * D), ring_tree(size_t(S) * D), ring_lin;
            for (auto& x : scratch) x = uint16_t(rng());
            for (auto& x : ring_tree) x = uint16_t(rng());
            ring_lin = ring_tree;
            const uint32_t packed = da::tree_pack_path(nodes, n_acc);
            for (size_t i = 0; i < size_t(n_acc) * D; ++i) {
                const int step = int(i / D), node = int((packed >> (3 * step)) & 7u);
                ring_tree[size_t((pos0 + step) % S) * D + i % D] = scratch[size_t(node) * D + i % D];
            }
            for (int k = 0; k < n_acc; ++k)
                for (int d = 0; d < D; ++d)
                    ring_lin[size_t((pos0 + k) % S) * D + d] = scratch[size_t(nodes[k]) * D + d];
            CHECK(ring_tree == ring_lin);
        }
        ++trees;
    }
    // tree_branch 2 with usable siblings must branch; a budget of 1 node is the anchor alone.
    {
        const int32_t chain[4] = {1, 2, 3, 4}, alt[2] = {7, 8};
        const auto t = ds::build_dspark_tree(0, chain, 4, alt, 2, 7, 2, V);
        CHECK(t.M == 7 && !t.is_chain() && t.n_spine == 4);
        const int8_t want_p[7] = {-1, 0, 0, 1, 1, 3, 5};
        const int32_t want_t[7] = {0, 1, 7, 2, 8, 3, 4};
        for (int m = 0; m < 7; ++m) CHECK(t.parent_idx[m] == want_p[m] && t.tok[m] == want_t[m]);
        const auto t4 = ds::build_dspark_tree(0, chain, 4, alt, 2, 4, 2, V);   // budget 5: siblings first
        CHECK(t4.M == 5 && t4.n_spine == 2);
        const auto t0 = ds::build_dspark_tree(0, chain, 4, alt, 2, 0, 2, V);
        CHECK(t0.M == 1);
        // markov_best_excluding: ArgmaxFinal's tie rule (higher index) and non-finite skip.
        const float inf = std::numeric_limits<float>::infinity();
        const float col[6] = {1.0f, 3.0f, 3.0f, std::numeric_limits<float>::quiet_NaN(), inf, 2.0f};
        CHECK(ds::markov_best_excluding(col, 6, 2) == 1);
        CHECK(ds::markov_best_excluding(col, 6, 1) == 2);
        const float none[2] = {-inf, std::numeric_limits<float>::quiet_NaN()};
        CHECK(ds::markov_best_excluding(none, 2, 0) == ds::kInvalidProposal);
        // Ties: excluding the higher of two equal maxima yields the lower one; equal maxima elsewhere -> higher index.
        const float tie[5] = {5.0f, 1.0f, 5.0f, 5.0f, 0.0f};
        CHECK(ds::markov_best_excluding(tie, 5, 3) == 2);
        CHECK(ds::markov_best_excluding(tie, 5, 0) == 3);
        CHECK(ds::markov_best_excluding(tie, 5, 4) == 3);
        // Confidence gating (B70_DSV41_DDTREE_MAX_CONF): confident steps keep the full chain.
        const float hi[2] = {0.95f, 0.90f}, lo[2] = {0.10f, 0.50f}, mix[2] = {0.95f, 0.20f};
        const float edge[2] = {0.85f, std::numeric_limits<float>::quiet_NaN()};
        const auto c_hi = ds::build_dspark_tree(0, chain, 4, alt, 2, 5, 2, V, hi, 0.85f);
        CHECK(c_hi.is_chain() && c_hi.M == 5);
        for (int m = 1; m < 5; ++m) CHECK(c_hi.tok[m] == chain[m - 1]);
        const auto c_edge = ds::build_dspark_tree(0, chain, 4, alt, 2, 5, 2, V, edge, 0.85f);   // == max: no sibling
        CHECK(c_edge.is_chain() && c_edge.M == 5);
        const auto c_lo = ds::build_dspark_tree(0, chain, 4, alt, 2, 5, 2, V, lo, 0.85f);
        CHECK(!c_lo.is_chain() && c_lo.M == 6 && c_lo.n_spine == 3);
        const auto c_nc = ds::build_dspark_tree(0, chain, 4, alt, 2, 5, 2, V);   // no conf: siblings allowed
        CHECK(c_nc.M == c_lo.M && c_nc.n_spine == c_lo.n_spine);
        for (int m = 0; m < c_lo.M; ++m) CHECK(c_nc.tok[m] == c_lo.tok[m] && c_nc.parent_idx[m] == c_lo.parent_idx[m]);
        const auto c_mix = ds::build_dspark_tree(0, chain, 4, alt, 2, 5, 2, V, mix, 0.85f);   // sibling at depth 2 only
        CHECK(!c_mix.is_chain() && c_mix.M == 6);
        {
            const int8_t wp[6] = {-1, 0, 1, 1, 2, 4};
            const int32_t wt[6] = {0, 1, 2, 8, 3, 4};
            for (int m = 0; m < 6; ++m) CHECK(c_mix.parent_idx[m] == wp[m] && c_mix.tok[m] == wt[m]);
        }
        CHECK(c_mix.M <= 6 && c_lo.M <= 6);   // kVerifyMax: MoE hit packs stay at 36

        // Wave-22F: compare the entire proposal against the same tree with ineligible alternatives removed.
        // At cap=4 every sibling costs one spine step, so a rejected sibling must also return its budget.
        static_assert(ds::kTreeMinConfDefault == 0.0f);
        constexpr float min_conf = 0.25f, max_conf = 0.85f;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        auto check_band = [&](const float* conf, float lower, bool first, bool second) {
            const int32_t eligible[2] = {first ? alt[0] : ds::kInvalidProposal, second ? alt[1] : ds::kInvalidProposal};
            for (int cap : {4, 7}) {
                const auto want = ds::build_dspark_tree(0, chain, 4, eligible, 2, cap, 2, V);
                const auto got = ds::build_dspark_tree(0, chain, 4, alt, 2, cap, 2, V, conf, max_conf, lower);
                CHECK(got.M == want.M && got.n_spine == want.n_spine);
                CHECK(got.is_chain() == (!first && !second));
                for (int m = 0; m < got.M; ++m)
                    CHECK(got.tok[m] == want.tok[m] && got.parent_idx[m] == want.parent_idx[m]);
            }
        };
        const float bounds[] = {min_conf, max_conf};
        const float adjacent[] = {std::nextafter(min_conf, 0.0f), std::nextafter(max_conf, 0.0f)};
        const float inside[] = {0.4f, 0.7f}, below[] = {0.0f, 0.1f}, invalid[] = {nan, -inf};
        check_band(bounds, min_conf, true, false);
        check_band(adjacent, min_conf, false, true);
        check_band(inside, min_conf, true, true);
        check_band(below, min_conf, false, false);
        check_band(below, ds::kTreeMinConfDefault, true, true);
        check_band(invalid, min_conf, false, false);
        check_band(inside, max_conf, false, false);
        check_band(inside, 0.9f, false, false);
        check_band(nullptr, min_conf, true, true);
        for (float lower : {-0.1f, -inf, inf, nan}) {
            check_band(inside, lower, false, false);
            check_band(nullptr, lower, false, false);
        }
    }
    return trees;
}

int main() {
    const auto meta = make_metadata();
    const int e = test_engram(meta);
    const int w = test_tree_walk();
    std::printf("w22d ddtree cpu: engram trees %d, walk trees %d: PASS\n", e, w);
    return 0;
}
