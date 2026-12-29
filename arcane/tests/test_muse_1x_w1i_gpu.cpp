// Muse Glimmer 1.5 on one B70, wave 1I: verification of up to 32 rows (B70_MUSE_WIDE_TREE).
//   host     planner, acceptance and path rows of trees of up to 32 nodes
//   gate_up  SplitGateUp32Kernel (muse_glimmer_int8_fast.hpp) against SplitKernel<MO, 2, KS, true> bit for bit and against FP64
//   split    the other int8 matrices at 32 rows: the threads that wide_ks picks, and M <= 16 as before
//   attn     EsimdGqa16SplitK<.., WIDE> (muse_glimmer_gqa16_decode.hpp) against FP64 and the narrow kernel, and the merge behind it
//   path     RoPE at the depth of a node, and the K/V and tap rows of an accepted path
//
//   (no flag)    everything. The last line is GPU_MUSE_W1I PASS or FAIL.
//   --only NAME  one of the stages     --no-bench, --no-num     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//   --sweep      gate_up: how the weights are read. attn: other split counts
//
// The planner needs no device: g++ -std=c++20 -pthread -DB70_SHARED_HOST_ONLY -fsanitize=address,undefined runs the host stage alone.
//
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others. Times are never a check. All data is
// synthetic, so the errors compare the kernels and are not the errors on model activations.
#ifndef B70_SHARED_HOST_ONLY
#include "gemma4_swa_kv_ring.hpp"
#include "muse_glimmer_dflash.hpp"
#include "muse_glimmer_fused.hpp"
#include "muse_glimmer_gqa16_decode.hpp"
#endif
#include "muse_glimmer_tree.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>


namespace mu = b70::muse;
namespace df = b70::muse::df2;
#ifndef B70_SHARED_HOST_ONLY
namespace ring = b70::gemma4_ring;
namespace i8 = b70::muse::i8fast;
namespace vn = b70::q4k_muse_vnni;
using half = sycl::half;
using i8::Mode;
#endif

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
template <class F>
void parallel(size_t n, F f) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
    for (auto& t : pool) t.join();
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}
struct Options {
    bool bench = true, num = true, sweep = false;
    int rounds = 5;
    std::string only;
    bool runs(const char* n) const { return only.empty() || only == n; }
};
int stages = 0;
template <class F>
void stage(const Options& o, const char* what, const F& run) {
    if (!o.runs(what)) return;
    ++stages;
    const auto start = std::chrono::steady_clock::now();
    run();
    std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
    std::fflush(stdout);
}

// ---- trees --------------------------------------------------------------------------------------------------------------
df::DdTreePlan plan_of(const std::vector<int>& parents) {
    df::DdTreePlan plan;
    plan.n = int(parents.size());
    for (int i = 0; i < plan.n; ++i) plan.parent[i] = int8_t(parents[i]), plan.tokens[i] = 1000 + 7 * i;
    df::finalize_tree_plan(plan);
    return plan;
}
struct Tree {
    std::string name;
    df::DdTreePlan plan;
};
// No path is longer than 16 rows: where one would be, it goes back to an ancestor instead.
std::vector<Tree> trees(int M) {
    std::vector<int> chain(M, -1), star(M, 0), comb(M, -1), deep(M, -1);
    const auto depths = [](const std::vector<int>& p, int i) { int d = 0; for (; p[i] >= 0; i = p[i]) ++d; return d; };
    star[0] = -1;
    for (int i = 1; i < M; ++i) {
        chain[i] = depths(chain, i - 1) < 15 ? i - 1 : 0;                          // chains of 16 rows from the root
        comb[i] = i < 2 ? i - 1 : i % 2 ? i - 2 : i - 1;                           // a leaf at every second node of the spine
        if (depths(comb, comb[i]) >= 15) comb[i] = 0;
        deep[i] = depths(deep, i - 1) < 15 ? i - 1 : deep[deep[deep[i - 1]]];      // leaves the bottom three rows up
    }
    std::vector<Tree> out{{"chain", plan_of(chain)}, {"star", plan_of(star)}, {"comb", plan_of(comb)}, {"deep", plan_of(deep)}};
    for (uint32_t seed : {1u, 2u, 3u}) {
        std::vector<int> p(M, -1);
        for (int i = 1; i < M; ++i) {
            int at = i - 1;
            for (uint32_t back = mix(seed * 100u + uint32_t(i)) % (seed + 2u); back && at; --back) at = p[at];
            while (depths(p, at) >= 15) at = p[at];
            p[i] = at;
        }
        out.push_back({"random" + std::to_string(seed), plan_of(p)});
    }
    return out;
}

// ---- host ---------------------------------------------------------------------------------------------------------------
template <class F>
bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}
using Path = std::vector<int32_t>;
// The planner from its definition: always take the open edge with the largest probability. `most` is how many edges were open at once.
std::set<Path> best_paths(int n_draft, const int32_t* ids, const float* scores, int nodes, double temp, double cut, size_t& most) {
    struct Edge { Path path; int depth, slot; double logp; };
    std::vector<Edge> open;
    std::set<Path> out;
    const auto expand = [&](const Path& path, int depth, int slot, double logp) {
        if (depth == n_draft) return;
        const float* row = scores + (size_t(depth) * df::topk + slot) * df::topk;
        std::map<int32_t, int> winner;   // a token in two slots counts once, with the larger score
        for (int k = 0; k < df::topk; ++k) {
            const auto [it, fresh] = winner.try_emplace(ids[depth * df::topk + k], k);
            if (!fresh && row[k] > row[it->second]) it->second = k;
        }
        double top = -INFINITY, sum = 0;
        for (auto [t, k] : winner) top = std::max(top, double(row[k]));
        for (auto [t, k] : winner) sum += std::exp((row[k] - top) / temp);
        for (auto [t, k] : winner) {
            Edge e{path, depth + 1, k, logp + (row[k] - top) / temp - std::log(sum)};
            e.path.push_back(t);
            open.push_back(std::move(e));
        }
    };
    expand({}, 0, 0, 0);
    while (int(out.size()) < nodes && !open.empty()) {
        most = std::max(most, open.size());
        const auto it = std::max_element(open.begin(), open.end(), [](const Edge& a, const Edge& b) { return a.logp < b.logp; });
        if (std::exp(it->logp) < cut) break;
        const Edge e = *it;
        open.erase(it);
        out.insert(e.path);
        if (int(out.size()) < nodes) expand(e.path, e.depth, e.slot, e.logp);
    }
    return out;
}
void host_tests() {
    size_t most = 0, full = 0, cases = 0;
    std::vector<int32_t> ids(size_t(df::proposals) * df::topk);
    std::vector<float> scores(ids.size() * df::topk);
    for (uint32_t seed = 0; seed < 600; ++seed) {
        const float spread = seed % 4 == 0 ? 0.01f : seed % 4 == 1 ? 1.0f : seed % 4 == 2 ? 3.0f : 8.0f;   // flat: the most open edges
        for (size_t i = 0; i < ids.size(); ++i)
            ids[i] = seed % 5 == 4 ? int32_t(mix(seed * 977u + uint32_t(i)) % 24u) : int32_t(i * 131 + seed);   // every fifth lattice repeats tokens
        for (size_t i = 0; i < scores.size(); ++i) scores[i] = spread * normal(mix(seed + 1u) + uint32_t(i));
        for (int nodes : {1, 7, 15, 16, 24, 30, 31})
            for (float cut : {0.0f, 0.005f, 0.01f, 0.02f}) {
                const int n_draft = seed % 3 ? 15 : 1 + int(seed / 3 % 15);
                const auto plan = df::build_ddtree_from_lattice(77, n_draft, ids.data(), scores.data(), nodes, 1.0f, cut);
                const auto want = best_paths(n_draft, ids.data(), scores.data(), nodes, 1.0, cut, most);
                std::set<Path> got;
                bool good = plan.n >= 1 && plan.n <= nodes + 1 && plan.tokens[0] == 77;
                for (int i = 1; good && i < plan.n; ++i) {
                    Path p;
                    uint32_t mask = 1u << i;
                    for (int d = 1; d <= plan.depth[i]; ++d) p.push_back(plan.tokens[plan.anc_row[i][d]]);
                    for (int a = plan.parent[i]; a >= 0; a = plan.parent[a]) mask |= 1u << a;
                    good = plan.parent[i] < i && plan.depth[i] <= n_draft && plan.anc_row[i][0] == 0 && plan.anc_row[i][plan.depth[i]] == i &&
                           plan.anc_mask[i] == mask && std::popcount(mask) == plan.depth[i] + 1;
                    got.insert(p);
                }
                check(good && got == want && int(got.size()) == plan.n - 1, "planner seed=" + std::to_string(seed) + " nodes=" + std::to_string(nodes) + " cut=" + std::to_string(cut));
                full += plan.n == 32, ++cases;

                // Acceptance: predictions that follow a path of the plan down to `leaf`, then leave the tree or meet a stop.
                for (int leaf : {plan.n - 1, int(mix(seed) % uint32_t(plan.n))}) {
                    int32_t pred[32], emitted[32];
                    int rows[32];
                    std::fill_n(pred, 32, -5);
                    for (int i = leaf; i > 0; i = plan.parent[i]) pred[plan.parent[i]] = plan.tokens[i];
                    const int d = plan.depth[leaf];
                    int keep = df::accept_ddtree(plan, pred, nullptr, emitted, rows);
                    bool ok = keep == d && emitted[d] == -5;
                    for (int j = 0; ok && j <= d; ++j) ok = rows[j] == plan.anc_row[leaf][j] && (!j || emitted[j - 1] == plan.tokens[rows[j]]);
                    const std::vector<int32_t> stops{plan.tokens[leaf]};
                    if (d && seed % 5 != 4) ok = ok && df::accept_ddtree(plan, pred, &stops, emitted, rows) == d - 1;
                    check(ok, "accept_ddtree seed=" + std::to_string(seed) + " leaf=" + std::to_string(leaf));
                }
            }
    }
    check(most > size_t(df::proposals) * df::topk, "the lattices open more edges than the old frontier held");
    check(full > 100, "plans of 32 rows");
    std::printf("NUM  host: %zu lattices, %zu plans of 32 rows, at most %zu edges open (old frontier %d, now %d)\n", cases, full, most, df::proposals * df::topk, 31 * df::topk);
    for (int nodes : {0, 32, 33})
        check(throws([&] { df::build_ddtree_from_lattice(1, 15, ids.data(), scores.data(), nodes); }), "the planner refuses this node count");
    check(throws([&] { df::build_ddtree_from_lattice(1, 16, ids.data(), scores.data(), 31); }), "the planner refuses 16 drafted tokens");

    // Plans at the limits.
    const auto finalize = [](int n, const auto& parent) {
        df::DdTreePlan p;
        p.n = n;
        for (int i = 0; i < std::min(n, 32); ++i) p.parent[i] = int8_t(i ? parent(i) : -1);
        df::finalize_tree_plan(p);
        return p;
    };
    check(throws([&] { finalize(33, [](int) { return 0; }); }) && throws([&] { finalize(0, [](int) { return 0; }); }), "33 rows and none are refused");
    check(throws([&] { finalize(17, [](int i) { return i - 1; }); }), "a path of 17 rows is refused");
    check(!finalize(16, [](int i) { return i - 1; }).is_tree && finalize(32, [](int) { return 0; }).anc_mask[31] == 0x80000001u, "a path of 16 rows, a star of 32");
    check(throws([&] { finalize(20, [](int i) { return i == 19 ? 17 : 0; }); }), "a parent that is no ancestor of the row above is refused");

    // Path rows.
    for (uint32_t seed = 0; seed < 4000; ++seed) {
        int rows[16] = {0}, n = 1;
        for (int r = 1; r < 32 && n < 16; ++r)
            if (mix(seed * 64u + uint32_t(r)) % 100u < 20u + seed % 70u) rows[n++] = r;
        const auto p = mu::tree_path_rows(rows, n);
        bool ok = sizeof p == 16;
        for (int j = 0; j < n; ++j) ok = ok && p.at(j) == rows[j];
        check(ok, "TreePathRows round trip");
    }
    int bad[17];
    for (int i = 0; i < 17; ++i) bad[i] = i;
    check(throws([&] { mu::tree_path_rows(bad, 17); }) && throws([&] { mu::tree_path_rows(bad, 0); }), "path lengths");
    bad[3] = 32;
    check(throws([&] { mu::tree_path_rows(bad, 4); }), "row 32 is refused");
    bad[3] = 2;
    check(throws([&] { mu::tree_path_rows(bad, 4); }), "a row twice is refused");

    // What the kernels get.
    for (int M = 1; M <= 32; ++M)
        for (const Tree& t : trees(M)) {
            const auto w = mu::tree_wide_meta(t.plan);
            bool ok = w.n == M;
            for (int m = 0; m < M; ++m) ok = ok && w.depth.node_depth(m) == t.plan.depth[m] && w.see[m] == t.plan.anc_mask[m];
            check(ok, "tree_wide_meta " + t.name);
            if (M > 16) { check(throws([&] { mu::tree_device_meta(t.plan); }), "TreeDeviceMeta refuses more than 16 rows"); continue; }
            const auto d = mu::tree_device_meta(t.plan);
            for (int m = 0; m < M; ++m) ok = ok && d.node_depth(m) == t.plan.depth[m];
            check(ok, "tree_device_meta " + t.name);
        }

    // The switch.
    for (const char* s : {"", "0"}) check(df::parse_wide_tree(s) == 0, "wide tree off");
    check(df::parse_wide_tree(nullptr) == 0 && df::parse_wide_tree("1") == 32, "wide tree default and 1");
    for (int v = -2; v <= 70; ++v) {
        const std::string s = std::to_string(v);
        if (v >= 25 && v <= 32) check(df::parse_wide_tree(s.c_str()) == v, "wide tree " + s);
        else if (v != 0 && v != 1) check(throws([&] { df::parse_wide_tree(s.c_str()); }), "wide tree refuses " + s);
    }
    for (const char* s : {"on", " 1", "32x", "1.5", "+32", "auto", "00", "01", "032", "99999999999999999999"})
        check(throws([&] { df::parse_wide_tree(s); }), std::string("wide tree refuses ") + s);
    static_assert(sizeof(mu::TreeDeviceMeta) == 136 && df::max_rows == 16 && df::block == 16 && df::proposals == 15 && df::kVerifyTreeMaxRows == 32);
}

#ifndef B70_SHARED_HOST_ONLY
// ---- device ---------------------------------------------------------------------------------------------------------------
constexpr size_t kFlush = size_t(128) << 20, kGuard = 4096;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
const float kScale = 1.0f / std::sqrt(128.0f);

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void put(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("Buffer::put");
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};
template <class T>
std::vector<float> normals(size_t n, uint32_t seed, T f) {
    std::vector<float> v(n);
    float* const p = v.data();
    parallel(256, [=](size_t t) { for (size_t i = t * n / 256; i < (t + 1) * n / 256; ++i) p[i] = f(uint32_t(i), normal(mix(seed) + uint32_t(i))); });
    return v;
}
struct Arm {
    std::string name;
    std::function<void(int layer)> run;
};
// Median microseconds per arm for all layers together, in the order 1 2 .. n n .. 2 1, L2 flushed before each. The first round warms up.
std::vector<double> abba(sycl::queue& q, uint8_t* flush, const std::vector<Arm>& arms, int layers, int rounds) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < layers; ++l) arms[a].run(l);
            q.wait_and_throw();
            if (round >= 0) t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
        }
    std::vector<double> med;
    for (auto& v : t) {
        std::sort(v.begin(), v.end());
        med.push_back((v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2);
    }
    return med;
}
std::vector<double> bench(sycl::queue& q, uint8_t* flush, const std::string& cell, const std::vector<Arm>& arms, int layers, int rounds) {
    const auto us = abba(q, flush, arms, layers, rounds);
    size_t best = 0;
    for (size_t a = 0; a < arms.size(); ++a) {
        if (us[a] < us[best]) best = a;
        std::printf("ABBA %-26s %-22s %8.1f us/layer %8.3f ms/%dL  x%.3f\n", cell.c_str(), arms[a].name.c_str(), us[a] / layers, us[a] * 1e-3, layers, us[0] / us[a]);
    }
    std::printf("PICK %-26s %s\n", cell.c_str(), arms[best].name.c_str());
    std::fflush(stdout);
    return us;
}
void must(bool ok) { if (!ok) throw std::runtime_error("a launcher refused"); }


// ---- int8 matrices ------------------------------------------------------------------------------------------------------
double rel(const float* got, const double* want, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        num += (got[i] - want[i]) * (got[i] - want[i]), den += want[i] * want[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}
std::vector<uint8_t> random_tiles(size_t bytes) {   // d, neg_min, then codes
    std::vector<uint8_t> tiles(bytes);
    uint8_t* const t0 = tiles.data();
    parallel(bytes / vn::kTileBytes, [=](size_t t) {
        float h[32];
        const uint32_t s = mix(0x9e3779b9u + uint32_t(t));
        for (uint32_t i = 0; i < 16; ++i) h[i] = 1e-3f * (1.0f + uniform01(s + i)), h[16 + i] = -7.5f * h[i];
        std::memcpy(t0 + t * vn::kTileBytes, h, sizeof h);
        for (size_t i = 128; i < size_t(vn::kTileBytes); i += 4) {
            const uint32_t v = mix(s + uint32_t(i));
            std::memcpy(t0 + t * vn::kTileBytes + i, &v, 4);
        }
    });
    return tiles;
}
// x . W^T in FP64 for one column. The tiles of a matrix: [N / 16][K / 256].
double dot64(const uint8_t* w, const float* x, int col, int K) {
    double y = 0;
    for (int b = 0; b < K / 256; ++b) {
        vn::PackedUniformQ4KTile16x256 t;
        std::memcpy(&t, w + (size_t(col / 16) * (K / 256) + b) * vn::kTileBytes, sizeof t);
        const auto* bytes = reinterpret_cast<const uint8_t*>(t.q[col % 16]);
        double qx = 0, sx = 0;
        for (int k = 0; k < 256; ++k) {
            const double v = x[b * 256 + k];
            qx += v * ((bytes[(k >> 6) * 32 + (k & 31)] >> (4 * ((k >> 5) & 1))) & 15), sx += v;
        }
        y += double(t.d[col % 16]) * qx + double(t.neg_min[col % 16]) * sx;
    }
    return y;
}
struct GemmVariant {
    std::string name;
    std::function<void(sycl::queue&, const i8::Args&)> run;
};
template <Mode MO, int KS>
void narrow_gate_up(sycl::queue& q, const i8::Args& a) { i8::submit<i8::SplitKernel<MO, 2, KS, true>>(q, a); }
template <Mode MO, int KS, i8::Read R>
void wide_gate_up(sycl::queue& q, const i8::Args& a) { i8::submit<i8::SplitGateUp32Kernel<MO, KS, R>>(q, a); }

template <Mode MO>
void gate_up_tests(sycl::queue& q, const Options& o, uint8_t* flush, const std::vector<uint8_t>& tiles, const uint8_t* pool) {
    using R = i8::Read;
    struct Arm32 { int ks; const char* read; void (*narrow)(sycl::queue&, const i8::Args&); void (*wide)(sycl::queue&, const i8::Args&); };
    std::vector<Arm32> arms;
    const auto add = [&]<int KS>() {
        arms.push_back({KS, "cached", narrow_gate_up<MO, KS>, wide_gate_up<MO, KS, R::cached>});
        arms.push_back({KS, "plain", narrow_gate_up<MO, KS>, wide_gate_up<MO, KS, R::plain>});
        arms.push_back({KS, "streaming", narrow_gate_up<MO, KS>, wide_gate_up<MO, KS, R::streaming>});
    };
    add.template operator()<1>(), add.template operator()<2>(), add.template operator()<3>();
    add.template operator()<4>(), add.template operator()<6>(), add.template operator()<8>();
    struct Shape { int N, K; };
    for (const Shape s : {Shape{19968, 6656}, {80, 2048}, {48, 256}}) {
        const bool target = s.N == 19968;
        const size_t w = vn::packed_bytes(s.N, s.K), n16 = size_t(16) * s.N;
        const auto xs = normals(size_t(32) * s.K, 91, [](uint32_t i, float f) { return i % 2411 == 77 ? f * 40.0f : f; });
        Buffer<float> x(q, xs.size()), y(q, 2 * n16 + kGuard / 4);
        Buffer<uint8_t> top(q, i8::scratch_bytes(16, s.K, MO)), low(q, top.n), rec(q, i8::scratch_bytes(32, s.K, MO));
        x.put(xs);
        constexpr int kLayers = 3;
        const auto args = [&](int M, int l, const uint8_t* r) {
            i8::Args a{};
            a.w0 = pool + size_t(l) * w, a.w1 = pool + size_t(kLayers + l) * w, a.y0 = y.p, a.n0 = s.N;
            a.rec = r, a.K = s.K, a.M = M, a.mtiles = i8::pad_rows(M) / 8;
            return a;
        };
        const auto result = [&](int M, const std::string& at, const auto& run) {
            q.memset(y.p, 0x5a, y.n * 4);
            run();
            auto v = y.get(y.n);
            check(std::all_of(v.begin() + size_t(M) * s.N, v.end(), [](float f) { return sycl::bit_cast<uint32_t>(f) == 0x5a5a5a5au; }), at + " writes past its rows");
            v.resize(size_t(M) * s.N);
            return v;
        };
        const std::string where = std::string("gate_up ") + i8::mode_name(MO) + " " + std::to_string(s.N) + "x" + std::to_string(s.K);
        const int fail0 = failures;
        if (o.num) {
            size_t exact = 0;
            for (int M : {17, 18, 23, 24, 25, 31, 32}) {
                must(i8::try_quant_act(q, x.p, top.p, top.n, 16, s.K, MO) && i8::try_quant_act(q, x.p, rec.p, rec.n, M, s.K, MO));
                must(M == 17 || i8::try_quant_act(q, x.p + size_t(16) * s.K, low.p, low.n, M - 16, s.K, MO));
                for (const Arm32& arm : arms) {
                    if (s.K / 256 < arm.ks) continue;
                    const std::string at = where + " M=" + std::to_string(M) + " ks" + std::to_string(arm.ks) + " " + arm.read;
                    const auto got = result(M, at, [&] { arm.wide(q, args(M, 0, rec.p)); });
                    const auto a = result(16, at, [&] { arm.narrow(q, args(16, 0, top.p)); });
                    check(!std::memcmp(got.data(), a.data(), n16 * 4), at + ": rows 0 .. 15 are those of 16 rows");
                    exact += n16;
                    // Rows from 16 on as a call of their own. SplitKernel<MO, 2, ..> also takes 2 .. 8 rows, if the records have two tiles.
                    if (M > 24) {
                        const auto b = result(M - 16, at, [&] { arm.narrow(q, args(M - 16, 0, low.p)); });
                        check(!std::memcmp(got.data() + n16, b.data(), b.size() * 4), at + ": rows 16 .. M - 1 are those of a call of their own");
                        exact += b.size();
                    }
                    if (arm.read != std::string("cached") || (M != 32 && M != 17)) continue;
                    // FP64 on a few columns, the rounding of the activations included. Both halves must be equally good.
                    const int cols = std::min(s.N, 48);
                    double e[2];
                    for (int h = 0; h < 2; ++h) {
                        const int r0 = h * 16, rows = std::min(16, M - r0);
                        std::vector<double> want(size_t(rows) * cols);
                        std::vector<float> part(want.size());
                        parallel(want.size(), [&](size_t i) {
                            const int m = r0 + int(i / cols), c = int(i % cols) * (s.N / cols / 16 * 16 + 1) % s.N;
                            const double g = dot64(tiles.data(), xs.data() + size_t(m) * s.K, c, s.K), u = dot64(tiles.data() + 3 * w, xs.data() + size_t(m) * s.K, c, s.K);
                            want[i] = g / (1 + std::exp(-g)) * u, part[i] = got[size_t(m) * s.N + c];
                        });
                        e[h] = rel(part.data(), want.data(), want.size());
                    }
                    check(e[0] < 0.08 && e[1] < 0.08, at + " relL2 against FP64 " + std::to_string(e[0]) + ", " + std::to_string(e[1]));
                    if (M == 32) std::printf("NUM  %s: relL2 against FP64 rows 0 .. 15 %.2e, 16 .. 31 %.2e\n", at.c_str(), e[0], e[1]);
                }
                // What the graph calls.
                const int ks = i8::wide_ks(s.N, s.K, MO, true);
                const auto a = args(M, 0, rec.p);
                const auto got = result(M, where, [&] { must(i8::try_gate_up_swiglu(q, a.w0, a.w1, x.p, rec.p, rec.n, y.p, s.N, s.K, M, MO, true)); });
                for (const Arm32& arm : arms)
                    if (arm.ks == ks && arm.read == std::string("cached"))
                        check(got == result(M, where, [&] { arm.wide(q, a); }), where + " M=" + std::to_string(M) + ": the launcher takes ks" + std::to_string(ks));
            }
            std::printf("NUM  %s: %zu values compared, 0-ULP to SplitKernel<MO, 2, KS, true>: %s\n", where.c_str(), exact, failures == fail0 ? "yes" : "see FAIL");
            std::fflush(stdout);
        }
        if (!o.bench || !target) continue;
        must(i8::try_quant_act(q, x.p, top.p, top.n, 16, s.K, MO) && i8::try_quant_act(q, x.p, rec.p, rec.n, 32, s.K, MO));
        std::vector<Arm> b{{"M=16 split ks1 (graph)", [&](int l) { narrow_gate_up<MO, 1>(q, args(16, l, top.p)); }},
                           {"M=16 split ks6", [&](int l) { narrow_gate_up<MO, 6>(q, args(16, l, top.p)); }},
                           {"M=32 team", [&](int l) { i8::submit<i8::TeamKernel<MO, MO == Mode::p256 ? 128 : 64, true>>(q, args(32, l, rec.p)); }}};
        for (const Arm32& arm : arms)
            if (o.sweep || arm.read == std::string("cached"))
                b.push_back({"M=32 ks" + std::to_string(arm.ks) + " " + arm.read, [&, arm](int l) { arm.wide(q, args(32, l, rec.p)); }});
        const auto us = bench(q, flush, where, b, kLayers, o.rounds);
        size_t best = 3;
        for (size_t i = 3; i < us.size(); ++i) if (us[i] < us[best]) best = i;
        std::printf("GATE_UP %-4s M=16 ks6 %.1f us | team %.1f us (%.3f) | best %s %.1f us: ratio to M=16 %.3f, %.3fx of team\n", i8::mode_name(MO), us[1] / kLayers,
                    us[2] / kLayers, us[2] / us[1], b[best].name.c_str(), us[best] / kLayers, us[best] / us[1], us[2] / us[best]);
        std::fflush(stdout);
    }
}
// The other matrices: what gemm launches from 17 rows on, that it keeps the bits of 16 rows with the same threads, and that up to 16
// rows nothing moved.
template <Mode MO>
void split_tests(sycl::queue& q, const Options& o, uint8_t* flush, const uint8_t* pool) {
    struct Matrix { const char* name; int N, K, layers; };
    for (const Matrix& c : {Matrix{"qkv_gate", 4608, 6656, 8}, {"wo", 6656, 4096, 8}, {"down", 6656, 19968, 6}, {"head", 202048, 6656, 1}}) {
        Buffer<float> x(q, size_t(32) * c.K), y(q, size_t(32) * c.N + kGuard / 4);
        Buffer<uint8_t> rec(q, i8::scratch_bytes(32, c.K, MO));
        x.put(normals(x.n, 91, [](uint32_t i, float f) { return i % 2411 == 77 ? f * 40.0f : f; }));
        const size_t w = vn::packed_bytes(c.N, c.K);
        const int ks16 = i8::select_ks(c.N, c.K), ks32 = i8::wide_ks(c.N, c.K, MO, false);
        const std::string where = std::string("split ") + c.name + " " + i8::mode_name(MO);
        const auto graph = [&](int M, int l, bool same) { must(i8::try_project(q, pool + size_t(l) * w, x.p, rec.p, rec.n, y.p, c.N, c.K, M, MO, same)); };
        const auto fixed = [&]<int MT>(int M, int ks) {
            must(i8::try_quant_act(q, x.p, rec.p, rec.n, M, c.K, MO));
            i8::Args a{};
            a.w0 = pool, a.y0 = y.p, a.n0 = c.N, a.rec = rec.p, a.K = c.K, a.M = M, a.mtiles = i8::pad_rows(M) / 8;
            i8::submit_split<MO, MT, false>(q, a, ks);
        };
        const auto result = [&](int M, const std::string& at, const auto& run) {
            q.memset(y.p, 0x5a, y.n * 4);
            run();
            auto v = y.get(y.n);
            check(std::all_of(v.begin() + size_t(M) * c.N, v.end(), [](float f) { return sycl::bit_cast<uint32_t>(f) == 0x5a5a5a5au; }), at + " writes past its rows");
            v.resize(size_t(M) * c.N);
            return v;
        };
        if (o.num) {
            const auto two = result(16, where, [&] { fixed.template operator()<2>(16, ks32); });
            for (int M : {2, 8, 9, 16, 17, 24, 25, 32}) {
                const std::string at = where + " M=" + std::to_string(M);
                const auto got = result(M, at, [&] { graph(M, 0, false); });
                const auto want = result(M, at, [&] {
                    if (M <= 8) fixed.template operator()<1>(M, ks16);
                    else if (M <= 16) fixed.template operator()<2>(M, ks16);
                    else fixed.template operator()<4>(M, ks32);
                });
                check(!std::memcmp(got.data(), want.data(), got.size() * 4), at + ": the threads of the table");
                if (M > 16) check(!std::memcmp(got.data(), two.data(), two.size() * 4), at + ": rows 0 .. 15 are those of 16 rows with ks" + std::to_string(ks32));
            }
            std::printf("NUM  %s: ks%d up to 16 rows, ks%d above\n", where.c_str(), ks16, ks32);
        }
        if (!o.bench) continue;
        must(i8::try_quant_act(q, x.p, rec.p, rec.n, 32, c.K, MO));
        Buffer<uint8_t> rec16(q, i8::scratch_bytes(16, c.K, MO));
        must(i8::try_quant_act(q, x.p, rec16.p, rec16.n, 16, c.K, MO));
        const auto run = [&]<int MT>(int l, int ks) {
            i8::Args a{};
            a.w0 = pool + size_t(l) * w, a.y0 = y.p, a.n0 = c.N, a.rec = MT == 2 ? rec16.p : rec.p, a.K = c.K, a.M = MT * 8, a.mtiles = MT;
            i8::submit_split<MO, MT, false>(q, a, ks);
        };
        std::vector<Arm> arms{{"M=16 ks" + std::to_string(ks16) + " (graph)", [&](int l) { run.template operator()<2>(l, ks16); }},
                              {"M=32 ks" + std::to_string(ks32) + " (graph)", [&](int l) { run.template operator()<4>(l, ks32); }}};
        if (ks16 != ks32) arms.push_back({"M=32 ks" + std::to_string(ks16), [&](int l) { run.template operator()<4>(l, ks16); }});
        const auto us = bench(q, flush, where, arms, c.layers, o.rounds);
        std::printf("WIDE %-9s %-5s M=16 %8.1f us | M=32 %8.1f us ratio %.3f\n", c.name, i8::mode_name(MO), us[0] / c.layers, us[1] / c.layers, us[1] / us[0]);
        std::fflush(stdout);
    }
}
// ks6 and ks8 of gate_up alone, with enough rounds to tell them apart.
template <Mode MO>
void gate_up_duel(sycl::queue& q, const Options& o, uint8_t* flush, const uint8_t* pool) {
    constexpr int N = 19968, K = 6656, L = 3;
    Buffer<float> x(q, size_t(32) * K), y(q, size_t(32) * N);
    Buffer<uint8_t> rec(q, i8::scratch_bytes(32, K, MO));
    x.put(normals(x.n, 91, [](uint32_t, float f) { return f; }));
    must(i8::try_quant_act(q, x.p, rec.p, rec.n, 32, K, MO));
    const size_t w = vn::packed_bytes(N, K);
    const auto args = [&](int l) {
        i8::Args a{};
        a.w0 = pool + size_t(l) * w, a.w1 = pool + size_t(L + l) * w, a.y0 = y.p, a.n0 = N, a.rec = rec.p, a.K = K, a.M = 32, a.mtiles = 4;
        return a;
    };
    using R = i8::Read;
    bench(q, flush, std::string("duel gate_up ") + i8::mode_name(MO), {{"M=32 ks6", [&](int l) { wide_gate_up<MO, 6, R::cached>(q, args(l)); }},
          {"M=32 ks8", [&](int l) { wide_gate_up<MO, 8, R::cached>(q, args(l)); }}}, L, 6 * o.rounds);
}

// ---- attention ------------------------------------------------------------------------------------------------------------
constexpr int kHeads = 32, kKv = 2, kHd = 128, kE = kHeads * kHd, kWindow = 2048, kCap = ring::ring_cap(kWindow), kRows = 2 * kCap + 64, kLayers = 52;
constexpr size_t kRow = size_t(kKv) * kHd;
struct Case {
    int M, pos, swa;
    const df::DdTreePlan* plan = nullptr;
    std::string kind = "linear";
    int end(int m) const { return pos + (plan ? plan->depth[m] : m) + 1; }
    int start(int m) const { return swa > 0 && end(m) > swa ? end(m) - swa : 0; }
    size_t key(int m, int t) const { return plan && t >= pos ? size_t(pos + plan->anc_row[m][t - pos]) : size_t(t); }
    size_t size() const { return size_t(M) * kE; }
    std::string name() const { return kind + " M=" + std::to_string(M) + " pos=" + std::to_string(pos) + " swa=" + std::to_string(swa); }
};
struct Cache {
    std::vector<float> k, v;   // values that FP16 holds exactly
    explicit Cache(bool outliers) : k(size_t(kRows) * kRow), v(k.size()) {
        parallel(size_t(kRows) * kKv, [&, outliers](size_t row) {
            for (size_t d = 0; d < size_t(kHd); ++d) {
                const size_t i = row * kHd + d;
                float a = normal(uint32_t(i) * 4u), b = normal(uint32_t(i) * 4u + 1u);
                if (outliers) {
                    if (d == 17 || d == 90) a *= 12.0f;
                    if (mix(uint32_t(i) + 77u) % 200 == 0) b *= 400.0f;
                    if (mix(uint32_t(row) + 5u) % 64 == 0) b *= 50.0f;
                }
                k[i] = float(half(a)), v[i] = float(half(b));
            }
        });
    }
};
// Flat rows, and rows with one key that stands out a little or a lot.
std::vector<float> queries(const Case& c, const Cache& kv, bool outliers) {
    std::vector<float> q(c.size());
    parallel(size_t(c.M) * kHeads, [&](size_t i) {
        const int m = int(i) / kHeads, h = int(i) % kHeads;
        const uint32_t id = mix(uint32_t(i) * 977u + uint32_t(c.pos) * 31u + 5u);
        const float pull = id % 4 == 0 ? 0.4f : id % 4 == 1 ? 1.5f : 0.0f;
        const int t = c.start(m) + int(mix(id) % uint32_t(c.end(m) - c.start(m)));
        const float* key = kv.k.data() + (c.key(m, t) * kKv + size_t(h) / 16) * kHd;
        for (int d = 0; d < kHd; ++d) {
            float v = normal(id + uint32_t(d) * 0x9e3779b9u) + (outliers ? 0.1f : 1.0f) * pull * key[d];
            if (outliers && d == 17) v *= 4.0f;
            q[i * kHd + d] = v;
        }
    });
    return q;
}
std::vector<double> reference(const Case& c, const std::vector<float>& q, const Cache& kv) {
    std::vector<double> out(c.size());
    parallel(size_t(c.M) * kHeads, [&](size_t i) {
        const int m = int(i) / kHeads, kvh = int(i) % kHeads / 16, lo = c.start(m), n = c.end(m) - lo;
        std::vector<double> s(n);
        double top = -INFINITY, sum = 0;
        for (int t = 0; t < n; ++t) {
            const float* k = kv.k.data() + (c.key(m, lo + t) * kKv + kvh) * kHd;
            double d = 0;
            for (int j = 0; j < kHd; ++j) d += double(q[i * kHd + j]) * double(k[j]);
            top = std::max(top, s[t] = d * double(kScale));
        }
        double* o = out.data() + i * kHd;
        for (int t = 0; t < n; ++t) {
            const double w = std::exp(s[t] - top);
            const float* v = kv.v.data() + (c.key(m, lo + t) * kKv + kvh) * kHd;
            sum += w;
            for (int d = 0; d < kHd; ++d) o[d] += w * double(v[d]);
        }
        for (int d = 0; d < kHd; ++d) o[d] /= sum;
    });
    return out;
}
struct Rig {
    sycl::queue& q;
    Buffer<half> k, v;
    Buffer<float> x, out;
    b70::GqaSplitKWorkspace splitk_ws;
    explicit Rig(sycl::queue& q) : q(q), k(q, size_t(kRows) * kRow), v(q, k.n), x(q, size_t(32) * kE), out(q, x.n + kGuard / 4) {
        splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    }
    // NaN outside the rows that some query of the call sees.
    void load(const Case& c, const Cache& kv, const std::vector<float>& qs) {
        int lo = c.pos;
        for (int m = 0; m < c.M; ++m) lo = std::min(lo, c.start(m));
        const size_t a = size_t(lo) * kRow, b = size_t(c.pos + c.M) * kRow;
        for (auto [buf, from] : {std::pair{&k, &kv.k}, {&v, &kv.v}}) {
            const std::vector<half> h(from->begin() + long(a), from->begin() + long(b));
            q.memset(buf->p, 0xff, buf->n * 2);
            q.memcpy(buf->p + a, h.data(), h.size() * 2).wait_and_throw();
        }
        x.put(qs);
    }
    template <class Launch>
    std::vector<float> run(size_t n, const std::string& what, Launch launch) {
        q.memset(out.p, 0xff, n * 4);
        q.memset(out.p + n, 0x5a, kGuard);
        launch();
        auto got = out.get(n + kGuard / 4);
        check(std::all_of(got.begin() + long(n), got.end(), [](float f) { return sycl::bit_cast<uint32_t>(f) == 0x5a5a5a5au; }), what + " writes past its output");
        got.resize(n);
        return got;
    }
};
// splits 0: as the graph calls it. gq: with the merge that writes records.
bool attend(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const float* x, const half* k, const half* v, float* out, int splits = 0, const mu::GqaGateQuant& gq = {}, bool* merged = nullptr) {
    if (c.M > 16) {
        const auto meta = c.plan ? mu::tree_wide_meta(*c.plan) : mu::TreeWideMeta{};
        const auto* m = c.plan ? &meta : nullptr;
        if (!splits) return mu::try_launch_muse_gqa16_xmx_wide(q, splitk_ws, x, k, v, out, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, m, gq, merged);
        mu::GqaXmxWideArgs a;
        if (!mu::gqa16_xmx_prepare(a, x, k, v, out, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, m, splits)) return false;
        mu::submit_gqa16_xmx<16, 1, 2, 1, true>(q, a, out, splitk_ws);
        return true;
    }
    const auto meta = c.plan ? mu::tree_device_meta(*c.plan) : mu::TreeDeviceMeta{};
    const auto* m = c.plan ? &meta : nullptr;
    if (!splits) return mu::try_launch_muse_gqa16_xmx(q, splitk_ws, x, k, v, out, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, m, gq, merged);
    mu::GqaXmxArgs a;
    if (!mu::gqa16_xmx_prepare(a, x, k, v, out, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, m, splits)) return false;
    mu::submit_gqa16_xmx<16, 1, 2, 1, false>(q, a, out, splitk_ws);
    return true;
}

// The bits that a row sees, tile by tile, against the definition, and the calls that are refused.
void geometry_tests() {
    alignas(64) static float f[32];
    alignas(64) static half h[32];
    const auto prepare = [&](mu::GqaXmxWideArgs& a, int M, int pos, int swa, const mu::TreeWideMeta* meta, int splits = 0) {
        return mu::gqa16_xmx_prepare(a, f, h, h, f, M, pos, kHeads, kKv, kHd, kScale, swa, meta, splits);
    };
    int most = 0, most32 = 0;
    const auto wide_see = [](const mu::GqaXmxWideArgs& a, int m) -> uint32_t {
        if (m < 16) {
            const uint64_t w = m < 4 ? a.see0 : m < 8 ? a.see1 : m < 12 ? a.see2 : a.see3;
            return uint32_t((w >> (16 * (m & 3))) & 0xffffu);
        }
        const int pair = (m - 16) >> 1;
        const uint64_t w = pair == 0 ? a.wsee0 : pair == 1 ? a.wsee1 : pair == 2 ? a.wsee2 : pair == 3 ? a.wsee3 :
                           pair == 4 ? a.wsee4 : pair == 5 ? a.wsee5 : pair == 6 ? a.wsee6 : a.wsee7;
        return uint32_t(w >> (32 * (m & 1)));
    };
    for (int M = 17; M <= 32; ++M) {
        auto ts = trees(M);
        ts.push_back({"linear", {}});
        for (int swa : {0, 5, 16, 20, 40, 2048})
            for (int pos : {0, 1, 15, 16, 17, 63, 316, 2040, 2048, 4080, 8191})
                for (const Tree& t : ts) {
                    const Case c{M, pos, swa, t.name == "linear" ? nullptr : &t.plan, t.name};
                    const auto meta = c.plan ? mu::tree_wide_meta(t.plan) : mu::TreeWideMeta{};
                    mu::GqaXmxWideArgs a;
                    bool good = prepare(a, M, pos, swa, c.plan ? &meta : nullptr) && a.lo >= 0 && a.lo <= pos && a.lo + a.prefix * 16 >= pos && a.splits >= 1 &&
                                a.splits <= a.prefix + 2 && a.splits <= mu::gqa16_max_splits(M, 32) &&
                                size_t(M) * 32 * 130 * size_t(a.splits) <= b70::detail::kGqaSplitkRowCapFloats;
                    most = std::max(most, a.splits);
                    if (M == 32) most32 = std::max(most32, a.splits);
                    for (int m = 0; good && m < M; ++m) {
                        const int depth = int(((m < 16 ? a.depth : a.depth_hi) >> (4 * (m & 15))) & 15u) + (m < 16 ? 0 : int(a.deep));
                        const int lo = std::max(0, a.window + depth);
                        good = depth == (c.plan ? c.plan->depth[m] : m) && (lo >= a.lo || lo >= pos) && std::min(lo, pos) == std::min(c.start(m), pos);
                        uint32_t want = 0;
                        for (int t2 = std::max(pos, c.start(m)); t2 < c.end(m); ++t2) want |= 1u << (c.key(m, t2) - size_t(pos));
                        good = good && wide_see(a, m) == want;
                    }
                    check(good, "wide geometry " + c.name());
                }
    }
    check(most32 == 15 && most == mu::gqa16_max_splits(17, 32), "max splits M=32 is 15 (" + std::to_string(most32) + "), overall " + std::to_string(most));
    mu::GqaXmxWideArgs a;
    for (int M : {1, 15, 16, 33, 48}) check(!prepare(a, M, 2048, 2048, nullptr), "the wide kernel refuses M=" + std::to_string(M));
    check(prepare(a, 32, 2048, 2048, nullptr, 15) && !prepare(a, 32, 2048, 2048, nullptr, 16) && !prepare(a, 32, 0, 2048, nullptr, 3) && prepare(a, 32, 0, 2048, nullptr, 2), "split counts");
    const auto good = mu::tree_wide_meta(trees(32)[4].plan);
    const auto broken = [&](auto change) {
        auto b = good;
        change(b);
        return !prepare(a, 32, 2048, 2048, &b);
    };
    check(prepare(a, 32, 2048, 2048, &good), "a tree of 32 rows");
    check(broken([](auto& b) { b.n = 31; }), "another row count");
    check(broken([](auto& b) { b.see[20] &= ~(1u << 20); }), "a row that does not see itself");
    check(broken([](auto& b) { b.see[20] |= 1u << 21; }), "a row that sees the next");
    check(broken([](auto& b) { b.see[20] &= ~1u; }), "a row without the root");
    check(broken([](auto& b) { b.depth.depth_hi ^= 1u; }), "a wrong depth");
    for (int sw = 0; sw < 2; ++sw)
        for (int ll = 0; ll < 2; ++ll)
            for (int M = -1; M <= 40; ++M) {
                check(mu::gqa16_xmx_policy_enabled(sw, ll, false, true, M) == (sw && !ll && M >= 1 && M <= 16), "policy without the switch");
                check(mu::gqa16_xmx_policy_enabled(sw, ll, false, true, M, 32) == (sw && !ll && M >= 1 && M <= 32), "policy of a wide tree");
                check(!mu::gqa16_xmx_policy_enabled(sw, ll, true, true, M, 32), "policy with an int8 cache");
            }
}
void attention_numerics(Rig& r) {
    for (bool outliers : {false, true}) {
        const Cache kv(outliers);
        const double cap = outliers ? 2e-3 : 3e-4;
        double worst = 0, worst16 = 0;
        std::string where;
        size_t cases = 0, same = 0;
        const auto one = [&](const Case& c) {
            const std::string at = std::string("attn ") + (outliers ? "outliers " : "") + c.name();
            const auto qs = queries(c, kv, outliers);
            r.load(c, kv, qs);
            const auto want = reference(c, qs, kv);
            const auto judge = [&](int splits) {
                const auto got = r.run(c.size(), at, [&] { check(attend(r.q, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, r.out.p, splits), at + " was refused"); });
                const double e = rel(got.data(), want.data(), want.size());
                check(e < cap, at + " splits=" + std::to_string(splits) + " relL2 " + std::to_string(e));
                double& w = c.M > 16 ? worst : worst16;
                if (c.M > 16 && e > w) where = at;
                w = std::max(w, e);
                ++cases;
                return got;
            };
            judge(0);
            if (c.M <= 16) return;
            const int tiles = (c.pos - std::max(0, c.start(0)) + 15) / 16 + 2;
            for (int s : {2, 7, 15}) if (s <= tiles) judge(s);
            // One split: rows 0 .. 15 have the bits of the narrow kernel. The first 16 rows of a plan are a plan.
            const auto got = judge(1);
            df::DdTreePlan head;
            Case n = c;
            n.M = 16;
            if (c.plan) {
                head = *c.plan;
                head.n = 16;
                df::finalize_tree_plan(head);
                n.plan = &head;
            }
            const auto low = r.run(n.size(), at, [&] { check(attend(r.q, r.splitk_ws, n, r.x.p, r.k.p, r.v.p, r.out.p, 1), at + " narrow was refused"); });
            check(!std::memcmp(got.data(), low.data(), low.size() * 4), at + ": rows 0 .. 15 are those of 16 rows");
            same += low.size();
        };
        for (int M : {16, 17, 20, 23, 24, 25, 28, 31, 32}) {
            if (outliers && M != 16 && M != 25 && M != 32) continue;
            const auto ts = trees(M);
            for (int pos : {0, 15, 316, 2048, 4080, 8191})
                for (int swa : {0, kWindow}) {
                    if ((swa && pos < 316) || (!swa && pos > 4080)) continue;
                    if (M != 32 && M != 17 && !swa && pos > 316) continue;
                    one({M, pos, swa});
                    for (size_t t = 0; t < ts.size(); ++t)
                        if (M == 32 || t == 4 || (M == 17 && t < 2)) one({M, pos, swa, &ts[t].plan, ts[t].name});
                }
        }
        const auto ts = trees(32);
        for (int swa : {5, 20, 300})   // windows shorter than the tail, than two tiles, and than the history
            for (int pos : {0, 3, 33, 700}) {
                one({32, pos, swa});
                one({32, pos, swa, &ts[4].plan, ts[4].name});
                one({32, pos, swa, &ts[3].plan, ts[3].name});
            }
        std::printf("NUM  attn %-8s %zu runs, worst relL2 against FP64: 17 .. 32 rows %.2e (%s), 16 rows %.2e | %zu values of rows 0 .. 15 compared with the narrow kernel\n",
                    outliers ? "outliers" : "normal", cases, worst, where.c_str(), worst16, same);
        std::fflush(stdout);
        if (outliers) continue;

        // V that is not finite in rows that a query must not see. Two poisoned rows: one in each tile of the tail.
        for (const char* kind : {"linear", "star", "random1"})
            for (int pos : {16, 316, 2048})
                for (int splits : {1, 2, 0})
                    for (float bad : {kInf, -kInf, kNan}) {
                        const Tree* t = nullptr;
                        for (const Tree& x : ts) if (x.name == kind) t = &x;
                        const Case c{32, pos, kWindow, t ? &t->plan : nullptr, kind};
                        const auto qs = queries(c, kv, false);
                        r.load(c, kv, qs);
                        const auto want = reference(c, qs, kv);
                        const std::vector<half> poison(kRow, half(bad));
                        const int rows[2] = {9, 27};
                        for (int p : rows) r.q.memcpy(r.v.p + size_t(pos + p) * kRow, poison.data(), kRow * 2).wait_and_throw();
                        const std::string at = "poisoned V " + c.name() + " splits=" + std::to_string(splits);
                        const auto got = r.run(c.size(), at, [&] { check(attend(r.q, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, r.out.p, splits), at); });
                        bool ok = true;
                        for (int m = 0; m < 32; ++m) {
                            bool sees = false;
                            for (int p : rows) sees = sees || (c.plan ? (c.plan->anc_mask[m] >> p & 1u) : p <= m);
                            if (!sees) ok = ok && rel(got.data() + size_t(m) * kE, want.data() + size_t(m) * kE, kE) < 3 * cap;
                            else ok = ok && std::any_of(got.begin() + long(m) * kE, got.begin() + long(m + 1) * kE, [](float f) { return !std::isfinite(f); });
                        }
                        check(ok, at + " reaches exactly the rows that see it");
                    }

        // The limit rejects a window that is short by one key, and a mask of linear rows for a tree.
        {
            const Case good{32, 316, 300, &ts[2].plan, "comb"};
            const auto qs = queries(good, kv, false);
            r.load(good, kv, qs);
            const auto want = reference(good, qs, kv);
            Case window = good, linear = good;
            window.swa = 299, linear.plan = nullptr;
            for (const Case& c : {window, linear})
                check(rel(r.run(c.size(), "control", [&] { must(attend(r.q, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, r.out.p)); }).data(), want.data(), want.size()) > 3 * cap, "the limit must reject a wrong window or mask");
        }

        // The same text in a ring, with its twin rows and NaN in every other row: the bits of the flat history.
        Buffer<half> rk(r.q, r.k.n), rv(r.q, r.k.n);
        int wrapped = 0;
        for (int pos : {2500, 4070, 4080, 4090, 4096, 5000, 6143, 6500, 8160, 8191})
            for (int M : {25, 32}) {
                const auto shapes = trees(M);
                const Case flat{M, pos, kWindow, &shapes[4].plan, "ring"};
                Case at = flat;
                at.pos = pos - ring::ring_shift(pos, kWindow, kCap);
                const auto qs = queries(flat, kv, false);
                r.load(flat, kv, qs);
                std::vector<half> hk(r.k.n, half(kNan)), hv(r.k.n, half(kNan));
                for (int t = std::max(0, pos + 1 - kWindow); t < pos + M; ++t)
                    for (int copy : {t % kCap, t % kCap + kCap})
                        for (size_t j = 0; j < kRow; ++j)
                            hk[size_t(copy) * kRow + j] = half(kv.k[size_t(t) * kRow + j]), hv[size_t(copy) * kRow + j] = half(kv.v[size_t(t) * kRow + j]);
                rk.put(hk), rv.put(hv);
                const auto a = r.run(flat.size(), "flat", [&] { must(attend(r.q, r.splitk_ws, flat, r.x.p, r.k.p, r.v.p, r.out.p)); });
                const auto b = r.run(flat.size(), "ring", [&] { must(attend(r.q, r.splitk_ws, at, r.x.p, rk.p, rv.p, r.out.p)); });
                check(std::all_of(a.begin(), a.end(), [](float f) { return std::isfinite(f); }) && !std::memcmp(a.data(), b.data(), a.size() * 4),
                      "ring M=" + std::to_string(M) + " pos=" + std::to_string(pos) + " at row " + std::to_string(at.pos) + " has the bits of the flat history");
                wrapped += at.pos != pos;
            }
        std::printf("NUM  attn ring: 20 calls, %d of them at another row than their position, 0-ULP: %s\n", wrapped, failures ? "see FAIL" : "yes");
    }
    sycl::queue loose(r.q.get_context(), r.q.get_device());
    check(!attend(loose, r.splitk_ws, {32, 2048, kWindow}, r.x.p, r.k.p, r.v.p, r.out.p), "an out-of-order queue is refused");
    check(!attend(r.q, r.splitk_ws, {32, 2048, kWindow}, r.x.p + 4, r.k.p, r.v.p, r.out.p), "unaligned Q is refused");
}

// ---- the merge behind it ----------------------------------------------------------------------------------------------------
void old_merge(sycl::queue& q, const float* po, const float* ms, float* attn, int M, int splits, const mu::GqaGateQuant& g) {
    constexpr int W = b70::detail::kGqaSplitkNsg * 16;
    q.parallel_for(sycl::nd_range<1>(size_t(M) * 32 * 16, W), b70::detail::GqaSplitKMergeKernel<128>{po, ms, attn, 32, splits});
    must(i8::try_attn_gate_quant(q, attn, g.gate, g.rec, g.cap, M, kE, g.mode));
}
void merge_numerics(Rig& r) {
    auto& q = r.q;
    constexpr size_t kParts = size_t(32) * 32 * 15;
    Buffer<float> po(q, kParts * 128), ms(q, kParts * 2), gate(q, size_t(32) * kE), attn(q, size_t(32) * kE);
    const size_t cap = i8::scratch_bytes(32, kE, Mode::p32);
    Buffer<uint8_t> rec(q, cap + kGuard);
    size_t cases = 0, bytes = 0;
    const auto untouched = [&] {
        const auto a = attn.get(attn.n);
        return std::all_of(a.begin(), a.end(), [](float f) { return sycl::bit_cast<uint32_t>(f) == 0x5a5a5a5au; });
    };
    for (int kind = 0; kind < 4; ++kind) {   // normal, outliers, special values, subnormals
        const auto rare = [](uint32_t i, uint32_t salt, uint32_t one_in) { return mix(i * 7u + salt) % one_in == 0; };
        const auto odd = [](uint32_t i) {
            const float v[] = {kNan, kInf, -kInf, -0.0f, 1e-41f, -3e-39f, 3e38f, -1e30f};
            return v[mix(i + 991u) % 8];
        };
        po.put(normals(po.n, 3u + kind, [=](uint32_t i, float v) {
            if (kind == 1 && rare(i, 1, 300)) v *= 1e4f;
            if (kind == 2 && rare(i, 2, 20000)) return odd(i);
            if (kind == 3) return rare(i, 3, 4) ? -0.0f : v * (rare(i / 4096, 4, 2) ? 1e-39f : 1e-30f);
            return v;
        }));
        ms.put(normals(ms.n, 13u + kind, [=](uint32_t i, float v) {
            const bool empty = rare(i / 2, 5, 9);
            if (kind == 2 && rare(i, 6, 1500)) return odd(i);
            if (i & 1) return empty ? 0.0f : kind == 3 && rare(i, 7, 5) ? 1e-40f * std::abs(v) : std::abs(v) * 3.0f + 0.5f;
            return empty ? -1.0e38f * mu::kLn2 : v * (kind ? 40.0f : 4.0f);
        }));
        gate.put(normals(gate.n, 23u + kind, [=](uint32_t i, float v) {
            if (kind == 1 && rare(i, 8, 50)) return v * 60.0f;
            if (kind == 2 && rare(i, 9, 3000)) return odd(i);
            return kind == 3 && rare(i, 10, 3) ? v * 1e-39f : v * 2.0f;
        }));
        for (Mode mode : {Mode::p32, Mode::p256})
            for (int M : {9, 16, 25, 26, 27, 28, 29, 30, 31, 32})
                for (int splits : {2, 5, 8, 15}) {
                    const mu::GqaGateQuant g{gate.p, rec.p, cap, mode};
                    const size_t n = i8::scratch_bytes(M, kE, mode);
                    q.memset(rec.p, 0x11, rec.n);
                    old_merge(q, po.p, ms.p, attn.p, M, splits, g);
                    const auto want = rec.get(n);
                    q.memset(rec.p, 0xa5, rec.n);
                    q.memset(attn.p, 0x5a, attn.n * 4);
                    must(mu::try_gqa16_merge_gate_quant(q, po.p, ms.p, M, splits, g));
                    const auto got = rec.get(rec.n);
                    const std::string at = "merge kind " + std::to_string(kind) + " " + i8::mode_name(mode) + " M=" + std::to_string(M) + " splits=" + std::to_string(splits);
                    check(!std::memcmp(got.data(), want.data(), n), at + ": the bytes of the two launches");
                    check(std::all_of(got.begin() + long(n), got.end(), [](uint8_t b) { return b == 0xa5; }), at + " writes past its records");
                    check(size_t(std::count(want.begin(), want.end(), uint8_t(0x11))) < n / 8, at + " wrote something");
                    bytes += n, ++cases;
                }
    }
    const mu::GqaGateQuant g{gate.p, rec.p, cap, Mode::p32};
    const auto ok = [&](int M, int s, mu::GqaGateQuant x) { return mu::gqa16_merge_gate_quant_ok(po.p, ms.p, M, s, x); };
    for (int M = 1; M <= 40; ++M) check(ok(M, 8, g) == ((M >= 2 && M <= 16 && i8::full_tiles(M)) || (M >= 25 && M <= 32)), "merge takes M=" + std::to_string(M));
    auto small = g;
    small.cap = cap - 1;
    check(!ok(32, 8, small), "merge refuses a small scratch");
    // Behind the attention, as the graph calls it.
    const Cache kv(false);
    gate.put(normals(gate.n, 23u, [](uint32_t, float f) { return 2.0f * f; }));
    int fused = 0;
    for (Mode mode : {Mode::p32, Mode::p256})
        for (int M : {16, 17, 24, 25, 31, 32})
            for (int pos : {0, 316, 2048})
                for (bool tree : {false, true}) {
                    const auto ts = trees(M);
                    const Case c{M, pos, kWindow, tree ? &ts[4].plan : nullptr, tree ? "tree" : "linear"};
                    r.load(c, kv, queries(c, kv, false));
                    const mu::GqaGateQuant gq{gate.p, rec.p, cap, mode};
                    const size_t n = i8::scratch_bytes(M, kE, mode);
                    const std::string at = std::string("attention + merge ") + i8::mode_name(mode) + " " + c.name();
                    q.memset(rec.p, 0x11, rec.n);
                    must(attend(q, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, attn.p));
                    must(i8::try_attn_gate_quant(q, attn.p, gate.p, rec.p, cap, M, kE, mode) || !i8::full_tiles(M));
                    const auto want = rec.get(n);
                    q.memset(rec.p, 0x11, rec.n);
                    q.memset(attn.p, 0x5a, attn.n * 4);
                    bool merged = false;
                    must(attend(q, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, attn.p, 0, gq, &merged));
                    q.wait_and_throw();
                    const int tiles = (pos + 15) / 16 + (M > 16 ? 2 : 1);
                    check(merged == (mu::gqa16_xmx_splits(M, tiles) > 1 && i8::full_tiles(M)), at + ": merged when there are splits and no empty tile");
                    if (!merged) continue;
                    check(rec.get(n) == want, at + ": the bytes of three launches");
                    check(untouched(), at + " leaves attn alone");
                    ++fused;
                }
    std::printf("NUM  merge: %zu cases, %zu record bytes, and %d calls behind the attention, 0-ULP: %s\n", cases, bytes, fused, failures ? "see FAIL" : "yes");
    std::fflush(stdout);
}
void attention_bench(Rig& r, uint8_t* flush, const Options& o) {
    auto& q = r.q;
    const Cache kv(false);
    std::vector<std::unique_ptr<Buffer<half>>> k, v;
    const size_t rows = 2048 + 64;
    const std::vector<half> hk(kv.k.begin(), kv.k.begin() + long(rows * kRow)), hv(kv.v.begin(), kv.v.begin() + long(rows * kRow));
    for (int l = 0; l < kLayers; ++l) {
        k.push_back(std::make_unique<Buffer<half>>(q, rows * kRow)), k.back()->put(hk);
        v.push_back(std::make_unique<Buffer<half>>(q, rows * kRow)), v.back()->put(hv);
    }
    Buffer<float> gate(q, size_t(32) * kE);
    gate.put(normals(gate.n, 23u, [](uint32_t, float f) { return 2.0f * f; }));
    const size_t cap = i8::scratch_bytes(32, kE, Mode::p32);
    Buffer<uint8_t> rec(q, cap);
    const auto t16 = trees(16), t32 = trees(32);
    const auto full = queries({32, 2048, kWindow}, kv, false);
    r.x.put(full);
    for (int pos : {316, 2048})
        for (bool tree : {false, true}) {
            const Case narrow{16, pos, kWindow, tree ? &t16[4].plan : nullptr, "narrow"}, wide{32, pos, kWindow, tree ? &t32[4].plan : nullptr, "wide"};
            const std::string at = std::string("attn ") + (tree ? "tree" : "linear") + " @" + std::to_string(pos);
            const auto arm = [&](const Case& c, int splits) { return [&, c, splits](int l) { must(attend(q, r.splitk_ws, c, r.x.p, k[l]->p, v[l]->p, r.out.p, splits)); }; };
            std::vector<Arm> arms{{"M=16", arm(narrow, 0)}, {"M=32 (graph)", arm(wide, 0)}};
            if (o.sweep) for (int s : {4, 6, 8, 11, 15}) if (s <= pos / 16) arms.push_back({"M=32 s=" + std::to_string(s), arm(wide, s)});
            const auto us = bench(q, flush, at, arms, kLayers, o.rounds);
            std::printf("WIDE %-18s M=16 %8.1f us | M=32 %8.1f us ratio %.3f\n", at.c_str(), us[0] / kLayers, us[1] / kLayers, us[1] / us[0]);
            if (!tree) continue;
            for (Mode mode : {Mode::p32, Mode::p256}) {
                const mu::GqaGateQuant g{gate.p, rec.p, cap, mode};
                const auto merged = [&](const Case& c) { return [&, c](int l) { bool m = false; must(attend(q, r.splitk_ws, c, r.x.p, k[l]->p, v[l]->p, r.out.p, 0, g, &m) && m); }; };
                const auto apart = [&](int l) { must(attend(q, r.splitk_ws, wide, r.x.p, k[l]->p, v[l]->p, r.out.p) && i8::try_attn_gate_quant(q, r.out.p, gate.p, rec.p, cap, 32, kE, mode)); };
                const auto u = bench(q, flush, at + " +merge " + i8::mode_name(mode), {{"M=16 fused", merged(narrow)}, {"M=32 fused", merged(wide)}, {"M=32 3 launches", apart}}, kLayers, o.rounds);
                std::printf("WIDE %-18s M=16 %8.1f us | M=32 %8.1f us ratio %.3f, with the merge %s\n", at.c_str(), u[0] / kLayers, u[1] / kLayers, u[1] / u[0], i8::mode_name(mode));
            }
        }
    std::fflush(stdout);
}

// ---- RoPE of a node, and the rows of an accepted path --------------------------------------------------------------------------
void path_tests(sycl::queue& q) {
    constexpr int kSpan = 2 * kCap;
    const auto id = [](uint32_t, float f) { return f; };
    const auto hx = normals(size_t(32) * kE, 201, id), hkb = normals(size_t(32) * kRow, 202, id), hvb = normals(size_t(32) * kRow, 203, id), hn = normals(256, 204, [](uint32_t, float f) { return 1.0f + 0.1f * f; });
    Buffer<float> x(q, hx.size()), kb(q, hkb.size()), vb(q, hvb.size()), norm(q, 256), y(q, hx.size()), yk(q, hkb.size());
    Buffer<half> ka(q, size_t(kSpan + 64) * kRow), va(q, ka.n), kc(q, ka.n), vc(q, ka.n);
    vb.put(hvb), norm.put(hn);
    size_t cases = 0;
    const auto same = [&](const auto& a, const auto& b, const std::string& what) {
        const auto u = a.get(a.n), w = b.get(b.n);
        check(!std::memcmp(u.data(), w.data(), a.n * sizeof(u[0])), what);
    };
    for (int M : {9, 16, 17, 25, 32})
        for (const Tree& t : trees(M))
            for (int pos : {0, 316, 4090, 8191}) {
                const auto wide = mu::tree_wide_meta(t.plan).depth;
                const bool rope = t.name != "star" || pos;
                const int cap = rope ? kCap : 0, row0 = rope ? pos - ring::ring_shift(pos, kWindow, kCap) : pos;
                const std::string at = t.name + " M=" + std::to_string(M) + " pos=" + std::to_string(pos);
                const auto fresh = [&](Buffer<float>& xx, Buffer<float>& kk, Buffer<half>& k, Buffer<half>& v) {
                    xx.put(hx), kk.put(hkb);
                    q.memset(k.p, 0x3a, k.n * 2), q.memset(v.p, 0x3a, v.n * 2);
                };
                // Row by row with the kernel for linear rows: a node rotates at pos + depth and is stored in its own row.
                fresh(y, yk, kc, vc);
                for (int m = 0; m < M; ++m)
                    mu::launch_qk_prep(q, y.p + size_t(m) * kE, yk.p + size_t(m) * kRow, vb.p + size_t(m) * kRow, norm.p, norm.p + 128, kc.p, vc.p, 1, kHeads, kKv, kHd, 1e-5f, rope,
                                       pos + t.plan.depth[m], 10000.0f, row0 + m, cap);
                const auto compare = [&](const char* kernel) { same(x, y, at + " Q " + kernel), same(kb, yk, at + " K " + kernel), same(ka, kc, at + " cache K " + kernel), same(va, vc, at + " cache V " + kernel); ++cases; };
                fresh(x, kb, ka, va);
                mu::launch_qk_prep_tree(q, x.p, kb.p, vb.p, norm.p, norm.p + 128, ka.p, va.p, M, kHeads, kKv, kHd, 1e-5f, rope, pos, 10000.0f, row0, cap, wide);
                compare("wide");
                if (M <= 16) {
                    fresh(x, kb, ka, va);
                    mu::launch_qk_prep_tree(q, x.p, kb.p, vb.p, norm.p, norm.p + 128, ka.p, va.p, M, kHeads, kKv, kHd, 1e-5f, rope, pos, 10000.0f, row0, cap, mu::tree_device_meta(t.plan));
                    compare("narrow");
                }
                // The rotation alone, on part of a head as well.
                for (int dim : {128, 64}) {
                    x.put(hx), y.put(hx);
                    mu::launch_rope_tree(q, x.p, M, kHeads, kHd, dim, pos, 10000.0f, wide);
                    for (int m = 0; m < M; ++m) b70::launch_rope(q, y.p + size_t(m) * kE, 1, kHeads, kHd, dim, pos + t.plan.depth[m], 10000.0f, false);
                    same(x, y, at + " RopeTree dim " + std::to_string(dim));
                }
            }
    const auto refused = [&](auto meta, int M) { return throws([&] { mu::launch_rope_tree(q, x.p, M, kHeads, kHd, 128, 0, 10000.0f, meta); }); };
    check(refused(mu::TreeDeviceMeta{}, 17) && refused(mu::TreeWideDepth{}, 33) && !refused(mu::TreeWideDepth{}, 32), "row counts of RopeTree");
    q.wait_and_throw();
    std::printf("NUM  path: QkPrepTree and RopeTree, %zu cases, 0-ULP to one row at a time: %s\n", cases, failures ? "see FAIL" : "yes");

    // Compaction of accepted paths. Layer 0 keeps the whole text, layer 1 a ring with twin rows.
    std::vector<half> h0(ka.n), v0(ka.n);
    for (size_t i = 0; i < h0.size(); ++i) h0[i] = sycl::bit_cast<half>(uint16_t(mix(uint32_t(i)) & 0x7bffu)), v0[i] = sycl::bit_cast<half>(uint16_t(mix(uint32_t(i) + 0x5000000u) & 0x7bffu));
    std::vector<half> hr = h0, vr = v0;
    for (auto* c : {&hr, &vr}) std::copy_n(c->begin(), size_t(kCap) * kRow, c->begin() + long(size_t(kCap) * kRow));
    Buffer<mu::MuseLayerKvDesc> descs(q, 2);
    descs.put({{ka.p, va.p, nullptr, nullptr, nullptr, nullptr, 0}, {kc.p, vc.p, nullptr, nullptr, nullptr, nullptr, kWindow}});
    Buffer<float> tap(q, size_t(32) * df::features);
    const auto htap = normals(tap.n, 301, id);
    size_t paths = 0;
    const auto compact = [&](const std::vector<int>& rows, int pos, int ring_pos) {
        const int n = int(rows.size());
        std::string at = "path";
        for (int r : rows) at += " " + std::to_string(r);
        ka.put(h0), va.put(v0), kc.put(hr), vc.put(vr), tap.put(htap);
        mu::launch_compact_muse_kv_path<false>(q, descs.p, 2, kKv, pos, ring_pos, kCap, rows.data(), n);
        q.parallel_for(sycl::nd_range<1>(df::features, 256), df::CompactTappedPathKernel{tap.p, mu::tree_path_rows(rows.data(), n), n}).wait_and_throw();
        const auto move = [&](std::vector<half> c, int base, bool twin) {
            const auto from = c;
            for (int j = 1; j < n; ++j)
                for (int dst : {base + j, twin ? (base + j < kCap ? base + j + kCap : base + j - kCap) : base + j})
                    std::copy_n(from.begin() + long(size_t(base + rows[j]) * kRow), kRow, c.begin() + long(size_t(dst) * kRow));
            return c;
        };
        const auto bits = [](const std::vector<half>& a, const std::vector<half>& b) { return !std::memcmp(a.data(), b.data(), a.size() * 2); };
        check(bits(ka.get(ka.n), move(h0, pos, false)) && bits(va.get(va.n), move(v0, pos, false)), at + " in the text at " + std::to_string(pos));
        check(bits(kc.get(kc.n), move(hr, ring_pos, true)) && bits(vc.get(vc.n), move(vr, ring_pos, true)), at + " in the ring at " + std::to_string(ring_pos));
        auto want = htap;
        for (int j = 1; j < n; ++j) std::copy_n(htap.begin() + long(size_t(rows[j]) * df::features), df::features, want.begin() + long(size_t(j) * df::features));
        check(tap.get(tap.n) == want, at + " in the taps");
        ++paths;
    };
    compact({0, 31}, 100, 2056);
    compact({0, 1, 17, 18, 31}, 8160, kCap - 16);
    compact({0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}, 3000, 3000);
    compact({0, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}, 0, kCap + 1);
    for (const Tree& t : trees(32))
        for (int leaf : {15, 16, 27, 31}) {
            const uint8_t* row = t.plan.anc_row[leaf];
            compact(std::vector<int>(row, row + t.plan.depth[leaf] + 1), 700 + leaf, kCap - 20 + leaf);
        }
    std::printf("NUM  path: %zu paths compacted, rows up to 31, 0-ULP: %s\n", paths, failures ? "see FAIL" : "yes");
}

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    Buffer<uint8_t> flush(q, kFlush);
    if (o.runs("gate_up") || o.runs("split")) {
        const auto tiles = random_tiles(vn::packed_bytes(202048, 6656));
        Buffer<uint8_t> pool(q, tiles.size());
        pool.put(tiles);
        stage(o, "gate_up", [&] {
            gate_up_tests<Mode::p256>(q, o, flush.p, tiles, pool.p);
            gate_up_tests<Mode::p32>(q, o, flush.p, tiles, pool.p);
            if (o.bench) gate_up_duel<Mode::p256>(q, o, flush.p, pool.p), gate_up_duel<Mode::p32>(q, o, flush.p, pool.p);
        });
        stage(o, "split", [&] {
            split_tests<Mode::p256>(q, o, flush.p, pool.p);
            split_tests<Mode::p32>(q, o, flush.p, pool.p);
        });
    }
    stage(o, "attn", [&] {
        Rig r(q);
        if (o.num) attention_numerics(r), merge_numerics(r);
        if (o.bench) attention_bench(r, flush.p, o);
    });
    stage(o, "path", [&] { if (o.num) path_tests(q); });
}
#endif
} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") o.bench = false;
        else if (a == "--no-num") o.num = false;
        else if (a == "--sweep") o.sweep = true;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) o.rounds = std::clamp(std::atoi(argv[++i]), 1, 1000);
        else {
            std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        stage(o, "host", [&] { host_tests(); });
#ifndef B70_SHARED_HOST_ONLY
        stage(o, "host", [&] { geometry_tests(); });
        if (o.only != "host") device_tests(o);
#endif
        check(stages > 0, "at least one stage ran");
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    const bool partial = !o.only.empty() || !o.bench || !o.num;
    std::printf("GPU_MUSE_W1I%s %s checks=%d failures=%d\n", partial ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
