// Wave-23F Track C: finite Markov softmax, sibling selection and target walk.
#include "../src/models/deepseek41_dspark_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace ds = b70::dsv41_dspark;
namespace da = b70::dsv41_attn;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

static void check_row(const float* col, int V, int32_t top) {
    int32_t alt = -99;
    float p1 = -1, p2 = -1;
    ds::markov_top2_probs(col, V, top, &alt, &p1, &p2);
    if (!col || V < 1 || top < 0 || top >= V) {
        CHECK(alt == ds::kInvalidProposal && p1 == 0 && p2 == 0);
        return;
    }
    int32_t id_only = -99;
    ds::markov_top2_probs(col, V, top, &id_only);
    CHECK(id_only == alt);
    if (V == 1 || std::any_of(col, col + V, [](float v) { return !std::isfinite(v); })) {
        CHECK(alt == ds::kInvalidProposal && p1 == 0.0f && p2 == 0.0f);
        return;
    }
    CHECK(alt >= 0 && alt == ds::markov_best_excluding(col, V, top));
    // Independent FP64 reference includes the whole tail, in index order.
    const double mx = *std::max_element(col, col + V);
    double sum = 0;
    const auto weight = [&](int v) { return std::exp(col[v] - mx); };
    for (int v = 0; v < V; ++v) sum += weight(v);
    const auto check_prob = [&](float got, int v) {
        const double ref = weight(v) / sum;
        CHECK(got >= 0 && got <= 1);
        CHECK(std::abs(got - ref) <= 4e-6 * ref + 1e-44);
    };
    check_prob(p1, top);
    check_prob(p2, alt);
}

static void test_softmax() {
    const float tie[] = {1e4f, -1e4f, 1e4f, 1e4f, 3};
    const float mixed[] = {kNan, 4, kInf, 4, -kInf, 5};
    const float none[] = {kNan, -kInf, kInf};
    const float single[] = {kNan, 1, -kInf};
    check_row(nullptr, 2, 0);
    check_row(tie, 0, 0);
    check_row(tie, -1, 0);
    check_row(tie, 5, -1);
    check_row(tie, 5, 5);
    check_row(tie, 1, 0);
    check_row(tie, 2, 0);
    check_row(none, 3, 1);
    check_row(single, 3, 1);
    for (int i = 0; i < 5; ++i) check_row(tie, 5, i);
    for (int i = 0; i < 6; ++i) check_row(mixed, 6, i);
    for (float poison : {kNan, kInf, -kInf}) {
        const float row[] = {4.0f, 3.0f, poison};
        check_row(row, 3, 0);  // poison outside the top two
        check_row(row, 3, 2);  // even the excluded entry must be checked
    }

    std::mt19937 rng(0x23f);
    for (int V : {1, 2, 3, 15, 16, 17, 127, 1023, 1024, 1025, 3073, 16385, ds::kVocab, 248320}) {
        std::vector<float> row(V, -1e4f);
        check_row(row.data(), V, V - 1);
        for (float& x : row) x = float(int(rng() % 129) - 64) * 0.125f;
        check_row(row.data(), V, ds::argmax_markov_proposal(row.data(), V));
        if (V > 1024) {
            row[0] = 1e4f;
            row[1023] = row[1024] = row[V - 1] = 9999.0f;
            check_row(row.data(), V, 0);
            row[V - 1] = kNan;
            check_row(row.data(), V, 0);
        }
    }
}

// Walk each root-to-node path, then force a miss. The emitted tokens must
// match a linear target rollout, including the last (bonus) token.
static void check_walk(const ds::DsparkTreeProposal& t) {
    const auto mask = t.mask();
    CHECK(da::tree_mask_valid(mask));
    for (int leaf = 0; leaf < t.M; ++leaf) {
        int path[da::kMaxTreeM], nodes[da::kMaxTreeM];
        int32_t out[da::kMaxTreeM];
        const int n = da::tree_path(mask, leaf, path);
        int step = 0;
        const int walked = ds::walk_dspark_tree(t, [&](int u) {
            CHECK(step < n && u == path[step]);
            ++step;
            return step < n ? t.tok[path[step]] : int32_t(9);
        }, [](int32_t) { return false; }, nodes, out);
        CHECK(walked == n && step == n && da::tree_path_valid(mask, nodes, n));
        CHECK(std::equal(path, path + n, nodes));
        for (int i = 0; i + 1 < n; ++i) CHECK(out[i] == t.tok[path[i + 1]]);
        CHECK(out[n - 1] == 9);
    }
}

static void test_margin() {
    static_assert(ds::kTreeMinAltProbDefault == 0.20f);
    static_assert(ds::kTreeMaxConfDefault == 0.70f);
    constexpr int32_t chain[] = {1, 2, 3, 4, 5}, alt[] = {7, 8};
    constexpr float conf[] = {0.25f, 0.50f};
    const float bounds[] = {std::nextafter(0.15f, 0.0f), 0.15f};
    const float upper[] = {1.0f, std::nextafter(1.0f, 0.0f)};
    const float both[] = {0.3f, 0.4f}, bad[] = {kNan, kInf}, neither[] = {-kInf, 0.0f};
    const float conf_edge[] = {0.25f, 0.85f}, conf_bad[] = {kNan, 0.24f};
    auto check = [&](const float* scores, const float* probs, float floor, bool first, bool second) {
        const int32_t eligible[] = {first ? 7 : -1, second ? 8 : -1};
        for (int node_cap : {5, 7}) {
            const auto want = ds::build_dspark_tree(0, chain, 5, eligible, 2, node_cap, 2);
            const auto got = ds::build_dspark_tree(0, chain, 5, alt, 2, node_cap, 2, ds::kVocab,
                                                   scores, 0.85f, 0.25f, probs, floor);
            CHECK(got.is_chain() == (!first && !second));
            CHECK(got.n_spine == (node_cap == 7 ? 5 : 5 - first - second));
            CHECK(got.M == 1 + got.n_spine + first + second);
            CHECK(got.M == want.M && got.n_spine == want.n_spine);
            for (int m = 0; m < got.M; ++m)
                CHECK(got.tok[m] == want.tok[m] && got.parent_idx[m] == want.parent_idx[m]);
            check_walk(got);
        }
    };
    check(conf, bounds, 0.15f, false, true);
    check(conf, upper, 1.0f, true, false);
    check(nullptr, bounds, 0.15f, false, true);
    check(conf, both, 0.15f, true, true);
    check(conf_edge, both, 0.15f, true, false);
    check(conf_bad, both, 0.15f, false, false);
    check(conf_edge, bounds, 0.15f, false, false);
    check(conf, bad, 0.15f, false, false);
    check(conf, neither, 0.15f, false, false);
    check(conf, nullptr, 0.15f, true, true);
    check(conf, bounds, 0.0f, true, true);
    check(conf, bad, 0.0f, true, true);
    check(conf, bad, -1.0f, true, true);
    check(conf_edge, bad, 0.0f, true, false);
    for (float floor : {kNan, kInf, -kInf, std::nextafter(1.0f, kInf)}) {
        check(conf, both, floor, false, false);
        check(nullptr, nullptr, floor, false, false);
    }

    // Same confidence and same top-two gap. In the first row the flat tail
    // brings p2 below the floor, which a two-token softmax would miss.
    std::vector<float> row(ds::kVocab, 0.0f);
    int32_t ids[2];
    float probs[2];
    row[1] = 11.0f;
    row[7] = 10.0f;
    ds::markov_top2_probs(row.data(), ds::kVocab, 1, &ids[0], nullptr, &probs[0]);
    row[1] = row[7] = 0.0f;
    row[2] = 20.0f;
    row[8] = 19.0f;
    ds::markov_top2_probs(row.data(), ds::kVocab, 2, &ids[1], nullptr, &probs[1]);
    CHECK(ids[0] == 7 && ids[1] == 8 && probs[0] < ds::kTreeMinAltProbDefault && probs[1] > ds::kTreeMinAltProbDefault);
    const auto tree = ds::build_dspark_tree(0, chain, 5, ids, 2, 7, 2, ds::kVocab, conf, 0.85f, 0.25f, probs);
    CHECK(tree.M == 7 && tree.n_spine == 5 && tree.tok[3] == 8 && tree.parent_idx[3] == 1);
    check_walk(tree);
}

int main() {
    test_softmax();
    test_margin();
    std::puts("w23f ddtree margin cpu: top2 softmax, sibling gates, spine and walk parity: PASS");
}
