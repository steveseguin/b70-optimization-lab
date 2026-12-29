// Muse Glimmer 1.5 DDTree host contracts and standalone kernel comparisons.
#include "muse_glimmer_dflash_host.hpp"
#include "muse_glimmer_tree.hpp"
#include "gemma4_swa_kv_ring.hpp"
#include <cstdio>
#include <limits>

namespace host_test {
using namespace b70::muse::df2;
static int checks = 0;
#define HOST_CHECK(cond) do { if (!(cond)) throw std::runtime_error("DDTree line " + \
    std::to_string(__LINE__) + ": " #cond); ++checks; } while (false)

template<class Exception = std::invalid_argument>
void rejects(auto fn) {
    try {
        fn();
    } catch (const Exception&) {
        ++checks;
        return;
    }
    throw std::runtime_error("DDTree accepted invalid input");
}

// Verify every root-to-node path, including paths that leave the spine.
void test_paths(const DdTreePlan& plan) {
    const auto meta = b70::muse::tree_device_meta(plan);
    for (int m = 0; m < plan.n; ++m) {
        int32_t predictions[max_rows]{}, emitted[max_rows]{};
        int rows[max_rows]{};
        const int depth = plan.depth[m];
        HOST_CHECK(meta.node_depth(m) == depth);
        const uint64_t packed = meta.ancestors(m);
        for (int pos : {125, 4093, 4098, 6143, 6144, 8190, 1048568}) {
            namespace ring = b70::gemma4_ring;
            ring::Config cfg{true, 2048, ring::ring_cap(2048)};
            const int row = ring::translate(cfg, pos, plan.n);
            HOST_CHECK(meta.physical(packed, row, row - 1) == size_t(row - 1));
            for (int d = 0; d <= depth; ++d) {
                const auto physical = meta.physical(packed, row, row + d);
                HOST_CHECK(physical == size_t(row + plan.anc_row[m][d]));
                HOST_CHECK(physical < size_t(cfg.rows()) && (physical ^ cfg.cap) < size_t(cfg.rows()));
            }
        }
        for (int d = 1; d <= depth; ++d)
            predictions[plan.anc_row[m][d - 1]] = plan.tokens[plan.anc_row[m][d]];
        predictions[m] = 900;
        bool spine = true;
        for (int stop = 0; stop <= depth; ++stop) {
            const std::vector<int32_t> stops{901, predictions[plan.anc_row[m][stop]]};
            const auto* active = stop == depth ? nullptr : &stops;
            const int keep = accept_ddtree(plan, predictions, active, emitted, rows);
            HOST_CHECK(keep == stop);
            for (int i = 0; i <= keep; ++i) {
                HOST_CHECK(rows[i] == plan.anc_row[m][i]);
                HOST_CHECK(emitted[i] == predictions[rows[i]]);
            }
            spine &= rows[keep] == keep;
            HOST_CHECK(is_identity_prefix(rows, keep + 1) == spine);
            if (!plan.is_tree) {
                HOST_CHECK(keep == b70::muse::accepted_prefix(plan.tokens, predictions, plan.n - 1, active));
                HOST_CHECK(std::equal(emitted, emitted + keep + 1, predictions));
            }
        }
    }
}

// Enumerate by depth sequences, independently of the planner's parent checks.
void shapes(DdTreePlan plan, std::array<int, max_rows> stack, int depth, int& count) {
    const int m = plan.n - 1;
    stack[depth] = m;
    plan.tokens[m] = 20 + m;
    finalize_tree_plan(plan);
    ++count;
    HOST_CHECK(plan.depth[m] == depth);
    HOST_CHECK(plan.is_tree == (depth != m));
    uint32_t mask_bits = 0;
    for (int i = 0; i <= depth; ++i) {
        HOST_CHECK(plan.anc_row[m][i] == stack[i]);
        mask_bits |= 1u << stack[i];
    }
    HOST_CHECK(plan.anc_mask[m] == mask_bits);
    test_paths(plan);
    if (plan.n == 8) return;
    ++plan.n;
    for (int d = 1; d <= depth + 1; ++d) {
        plan.parent[m + 1] = int8_t(stack[d - 1]);
        shapes(plan, stack, d, count);
    }
}

void lattice() {
    int32_t ids[proposals * topk];
    float scores[proposals * topk * topk]{};
    for (int i = 0; i < proposals * topk; ++i) ids[i] = 100 + i;
    auto build = [&](int n = proposals, int budget = proposals, float temp = 1.f, float cut = 0.02f) {
        return build_ddtree_from_lattice(88, n, ids, scores, budget, temp, cut);
    };
    auto plan = build();
    HOST_CHECK(plan.n == max_rows && plan.is_tree && plan.tokens[0] == 88);
    for (int i = 1; i < max_rows; ++i)
        HOST_CHECK(plan.parent[i] == 0 && plan.tokens[i] == ids[i - 1]);
    HOST_CHECK(build(7, 7, 1.f, 0.1f).n == 1);
    HOST_CHECK(build(1, 4, 1.f, 1.f / topk).n == 5);
    for (int d = 0; d < proposals; ++d) scores[(d * topk + d) * topk + d + 1] = 20.f;
    plan = build();
    HOST_CHECK(plan.n == max_rows && !plan.is_tree);
    for (int i = 1; i < max_rows; ++i)
        HOST_CHECK(plan.tokens[i] == ids[(i - 1) * topk + i]);
    HOST_CHECK(build(4).n == 5);
    HOST_CHECK(build(7, 7, 100.f, 0.1f).n == 1);

    // A duplicate's better slot leads to a different second-level token.
    // Root ranks 2, 3, 1 in score order. DFS must put 2's child before 3.
    std::fill_n(scores, proposals * topk * topk, -std::numeric_limits<float>::infinity());
    ids[0] = ids[2];
    ids[4] = -1;
    ids[5] = vocab;
    scores[0] = scores[1] = 0.f;
    scores[2] = 2.f;
    scores[3] = 1.f;
    scores[4] = scores[5] = 99.f;
    scores[6] = std::numeric_limits<float>::quiet_NaN();
    scores[7] = std::numeric_limits<float>::infinity();
    scores[topk * topk] = scores[(topk + 2) * topk + 9] = 1.f;
    plan = build();
    HOST_CHECK(plan.n == 5 && plan.is_tree);
    HOST_CHECK(plan.tokens[1] == ids[2] && plan.tokens[2] == ids[topk + 9]);
    HOST_CHECK(plan.parent[2] == 1 && plan.tokens[3] == ids[3] && plan.tokens[4] == ids[1]);
    scores[0] = scores[2];
    HOST_CHECK(build().tokens[2] == ids[topk]);
    HOST_CHECK(build(7, 7, 1.f, 0.6f).n == 3); // deduplicated mass > 0.6
    HOST_CHECK(build(7, 7, 0.01f, 0.9f).n == 3);
    scores[0] = scores[1] = scores[2] = 1.f;
    plan = build(2, 3, 1.f, 0.f);
    HOST_CHECK(plan.tokens[1] == ids[0] && plan.tokens[2] == ids[1] && plan.tokens[3] == ids[3]);
    HOST_CHECK(plan.depth[3] == 1); // tied children of parent zero win over parent one
    std::fill_n(scores, topk, -std::numeric_limits<float>::infinity());
    HOST_CHECK(build().n == 1);
    for (int bad : {-1, 0, 16}) rejects([&] { build(bad); });
    for (int bad : {-1, 0, 32}) rejects([&] { build(1, bad); });
    for (float bad : {-1.f, 0.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        rejects([&] { build(1, 1, bad); });
    for (float bad : {-1.f, 1.1f, std::numeric_limits<float>::quiet_NaN()})
        rejects([&] { build(1, 1, 1.f, bad); });
}

void policy() {
    for (int mode = 0; mode <= 2; ++mode) {
        HOST_CHECK(ddtree_enabled(mode, nullptr) == (mode != 0));
        for (const char* s : {"", "auto", "AUTO"}) HOST_CHECK(ddtree_enabled(mode, s) == (mode != 0));
        for (const char* s : {"1", "TRUE", "true", "on", "ON", "Yes"}) HOST_CHECK(ddtree_enabled(mode, s));
        for (const char* s : {"0", "False", "false", "OFF", "off", "no"}) HOST_CHECK(!ddtree_enabled(mode, s));
        for (const char* s : {"auto ", "2", " bad"}) rejects([&] { ddtree_enabled(mode, s); });
    }
    HOST_CHECK(parse_ddtree_nodes(nullptr) == 0 && parse_ddtree_nodes("") == 0);
    HOST_CHECK(parse_ddtree_cut(nullptr) == 0.02f && parse_ddtree_temp(nullptr) == 1.f);
    HOST_CHECK(parse_ddtree_cut("0") == 0.f && parse_ddtree_cut("1") == 1.f);
    HOST_CHECK(parse_ddtree_temp(".5") == 0.5f && parse_ddtree_temp("2e2") == 200.f);
    for (int i = 1; i <= proposals; ++i) HOST_CHECK(parse_ddtree_nodes(std::to_string(i).c_str()) == i);
    for (const char* s : {"-1", "nan", "inf", "1e99", " 1", "1x", "3 ", "abc"}) {
        rejects([&] { parse_ddtree_cut(s); });
        rejects([&] { parse_ddtree_nodes(s); });
        rejects([&] { parse_ddtree_temp(s); });
    }
    rejects([] { parse_ddtree_cut("1.1"); });
    rejects([] { parse_ddtree_temp("0"); });
    rejects([] { parse_ddtree_nodes("0"); });
    rejects([] { parse_ddtree_nodes("16"); });
}
} // namespace host_test

int host_tests() {
    using namespace host_test;
    int count = 0;
    shapes({}, {}, 0, count);
    HOST_CHECK(count == 626);
    for (int bad : {0, 33})
        rejects<std::logic_error>([&] { DdTreePlan p; p.n = bad; finalize_tree_plan(p); });
    rejects<std::logic_error>([] { DdTreePlan p; p.parent[0] = 0; finalize_tree_plan(p); });
    for (int parent : {-1, 1, 3}) {
        DdTreePlan p;
        p.n = 4;
        p.parent[3] = int8_t(parent); // node one closed by sibling two
        rejects<std::logic_error>([&] { finalize_tree_plan(p); });
    }
    lattice();
    policy();
    std::printf("MUSE_W24J_HOST_PASS shapes=%d checks=%d\n", count, checks);
    return 0;
}
#undef HOST_CHECK

#ifndef B70_SHARED_HOST_ONLY
#define B70_MUSE_DDTREE_STANDALONE
#include "muse_glimmer_dflash.hpp"
#include "muse_glimmer_fused.hpp"
#include <bit>
#include <cstring>
#include <random>

namespace gpu {
using namespace b70;
using namespace b70::muse;
namespace df = b70::muse::df2;
namespace ring = b70::gemma4_ring;

struct Buffers {
    sycl::queue& q;
    std::vector<void*> allocated;
    explicit Buffers(sycl::queue& queue) : q(queue) {}
    ~Buffers() {
        q.wait();
        for (auto p : allocated) sycl::free(p, q);
    }
    template<class T> T* alloc(size_t n, bool host = false) {
        T* p = host ? sycl::malloc_host<T>(n, q) : sycl::malloc_device<T>(n, q);
        if (!p) throw std::bad_alloc();
        allocated.push_back(p);
        return p;
    }
    template<class T> T* upload(const std::vector<T>& src) {
        T* p = alloc<T>(src.size());
        q.copy(src.data(), p, src.size()).wait_and_throw();
        return p;
    }
};

size_t checked = 0;
template<class T> void exact(const T* a, const T* b, size_t n, const char* what) {
    if (std::memcmp(a, b, n * sizeof(T))) {
        size_t i = 0;
        while (i < n && !std::memcmp(a + i, b + i, sizeof(T))) ++i;
        throw std::runtime_error(std::string(what) + " mismatch at " + std::to_string(i));
    }
    checked += n;
}

void lattice(sycl::queue& q) {
    using namespace df;
    Buffers mem(q);
    constexpr int N = proposals * topk, anchor = N;
    auto* cand = mem.alloc<sampler::Cand>(N, true);
    auto* counts = mem.alloc<uint32_t>(proposals, true);
    auto* ids = mem.alloc<int32_t>(N, true);
    auto* scores = mem.alloc<float>(N * topk, true);
    auto* gates = mem.alloc<float>(proposals * rank, true);
    auto* pred = mem.alloc<uint16_t>((N + 1) * rank, true);
    auto* succ = mem.alloc<uint16_t>(N * rank, true);
    // Small dyadic inputs make every intermediate exact, including a serial CPU sum.
    std::mt19937 rng(45);
    auto value = [&] { return float(int(rng() % 31) - 15) / 16.f; };
    auto bf = [&] { return uint16_t(std::bit_cast<uint32_t>(value()) >> 16); };
    auto fp = [](uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); };
    std::generate_n(gates, proposals * rank, value);
    std::generate_n(pred, (N + 1) * rank, bf);
    std::generate_n(succ, N * rank, bf);
    for (int i = 0; i < N; ++i) cand[i] = {value(), uint32_t((i * 13) % N)};
    for (int n = 1; n <= proposals; ++n) for (bool invalid : {false, true}) {
        std::fill_n(counts, proposals, topk);
        if (invalid) counts[n / 2] = topk - 1;
        const auto saved = cand[1];
        if (invalid) cand[1].id = vocab;
        std::fill_n(ids, N, -9);
        std::fill_n(scores, N * topk, 987.f);
        q.parallel_for(sycl::nd_range<1>(n * topk * 16, 16),
                       LatticeScoreKernel{cand, counts, pred, succ, gates, scores, ids, anchor}).wait_and_throw();
        for (int s = 0; s < n; ++s) for (int k = 0; k < topk; ++k) {
            const auto c = cand[s * topk + k];
            const int32_t id = counts[s] == topk && c.id < vocab ? int32_t(c.id) : -1;
            exact(&id, ids + s * topk + k, 1, "candidate");
            for (int p = 0; p < topk; ++p) {
                const int prev = s == 0 ? anchor : int(cand[(s - 1) * topk + p].id);
                float score = -std::numeric_limits<float>::infinity();
                if (!s && p) score = 987.f;
                else if (id >= 0 && prev >= 0 && prev < vocab && (!s || counts[s - 1] == topk)) {
                    float dot = 0.f;
                    for (int d = 0; d < rank; ++d)
                        dot += gates[s * rank + d] * fp(pred[prev * rank + d]) * fp(succ[id * rank + d]);
                    score = c.logit + dot;
                }
                exact(&score, scores + (s * topk + p) * topk + k, 1, "lattice score");
            }
        }
        cand[1] = saved;
    }
    std::printf("LATTICE cases=14 checks=%zu\n", checked);
}

constexpr int M = 8, HD = 128, NH = 8, NK = 2, QD = NH * HD, KD = NK * HD;
constexpr int W = 2048, C = ring::ring_cap(W), rows = 2 * C;
constexpr float eps = 1e-5f, scale = .08838835f, theta = 500000.f;

template<bool Q8> MuseLayerKvDesc cache(Buffers& mem, int window, int capacity = rows) {
    MuseLayerKvDesc x{};
    x.window = window;
    if constexpr (Q8) {
        x.k_q8 = mem.alloc<int8_t>(capacity * KD);
        x.v_q8 = mem.alloc<int8_t>(capacity * KD);
        x.k_sc = mem.alloc<sycl::half>(capacity * KD / 32);
        x.v_sc = mem.alloc<sycl::half>(capacity * KD / 32);
    } else {
        x.k_f16 = mem.alloc<sycl::half>(capacity * KD);
        x.v_f16 = mem.alloc<sycl::half>(capacity * KD);
    }
    return x;
}

template<bool Q8> void compact(sycl::queue& q) {
    const size_t before = checked;
    Buffers mem(q);
    constexpr int full_pos = 2 * C - 2;
    ring::Config cfg{true, W, C};
    const int rp = ring::translate(cfg, full_pos, M);
    std::vector<MuseLayerKvDesc> layers{cache<Q8>(mem, 0, full_pos + M), cache<Q8>(mem, W)};
    auto* desc = mem.upload(layers);
    std::vector<float> original(M * df::features);
    for (size_t i = 0; i < original.size(); ++i) original[i] = float(i + 1);
    auto* tapped = mem.alloc<float>(original.size());
    for (const std::vector<int>& path : std::vector<std::vector<int>>{{0,2,3,5}, {0,1,4,7}, {0,2,3,4,5,6,7}}) {
        const int count = int(path.size());
        auto visit = [&](bool check) {
            std::mt19937 rng(55);
            for (const auto& x : layers) {
                const int start = x.window ? rp : full_pos;
                auto field = [&]<class T>(T* p, int width) {
                    std::vector<T> seed(M * width), got(seed.size());
                    for (auto& v : seed) v = T(int(rng() % 241) - 120);
                    if (!check) {
                        q.copy(seed.data(), p + start * width, seed.size()).wait_and_throw();
                        if (x.window)
                            for (int j = 0; j < M; ++j)
                                q.memset(p + ((start + j) ^ C) * width, 0, width * sizeof(T));
                        return;
                    }
                    q.copy(p + start * width, got.data(), got.size()).wait_and_throw();
                    for (int j = 0; j < M; ++j) {
                        auto* expected = seed.data() + (j < count ? path[j] : j) * width;
                        exact(expected, got.data() + j * width, width, "KV");
                        if (x.window && j && j < count) {
                            q.copy(p + ((start + j) ^ C) * width, got.data(), width).wait_and_throw();
                            exact(expected, got.data(), width, "KV twin");
                        }
                    }
                };
                if constexpr (Q8) {
                    field(x.k_q8, KD); field(x.k_sc, KD / 32);
                    field(x.v_q8, KD); field(x.v_sc, KD / 32);
                } else {
                    field(x.k_f16, KD); field(x.v_f16, KD);
                }
            }
        };
        visit(false);
        launch_compact_muse_kv_path<Q8>(q, desc, int(layers.size()), NK, full_pos, rp, C, path.data(), count);
        visit(true);
        if constexpr (!Q8) {
            q.copy(original.data(), tapped, original.size());
            q.parallel_for(sycl::nd_range<1>(df::features, 256),
                           df::CompactTappedPathKernel{tapped, tree_path_rows(path.data(), count), count});
            std::vector<float> got(original.size());
            q.copy(tapped, got.data(), got.size()).wait_and_throw();
            for (int j = 0; j < M; ++j)
                exact(original.data() + (j < count ? path[j] : j) * df::features,
                      got.data() + j * df::features, df::features, "tapped");
        }
    }
    std::printf("COMPACT q8=%d paths=3 checks=%zu\n", Q8, checked - before);
}

template<bool Q8> void attention(sycl::queue& q, int w) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    const size_t before = checked;
    Buffers mem(q);
    std::mt19937 rng(278);
    std::normal_distribution<float> dist(0.f, .7f);
    auto input = [&](int n) {
        std::vector<float> a(n);
        for (float& x : a) x = dist(rng);
        return mem.upload(a);
    };
    auto tree = cache<Q8>(mem, w), serial = cache<Q8>(mem, w);
    auto *prefix_k = input(C * KD), *prefix_v = input(C * KD);
    auto *q0 = input(M * QD), *k0 = input(M * KD), *v = input(M * KD);
    auto *qn = input(HD), *kn = input(HD);
    auto *tq = mem.alloc<float>(M * QD), *sq = mem.alloc<float>(M * QD);
    auto *tk = mem.alloc<float>(M * KD), *sk = mem.alloc<float>(M * KD);
    auto *to = mem.alloc<float>(M * QD), *so = mem.alloc<float>(M * QD);
    // K and V snapshots in DFS order. Save the serial row before a sibling
    // at the same depth replaces it, then compare primary and mirrored rows.
    constexpr int span = M * KD;
    auto* snapshots = Q8 ? nullptr : mem.alloc<sycl::half>(6 * span);
    auto write = [&](const MuseLayerKvDesc& x, float* k, float* val, int n, int row) {
        if constexpr (Q8) launch_kv_write_q8(q, k, val, x.k_q8, x.k_sc, x.v_q8, x.v_sc, n, row, NK, HD);
        else launch_kv_write_f16(q, k, val, x.k_f16, x.v_f16, n, row, NK, HD);
    };
    constexpr int8_t shapes[][M] = {
        {-1,0,0,0,0,0,0,0}, {-1,0,1,2,2,1,0,6}, {-1,0,1,2,3,4,5,1}
    };
    int cases = 0;
    for (int pos : {0, 125, 126, 127, 128, 129, 130, 131, 189, C - 3, C + 2, C + W - 3, C + W + 1}) {
        ring::Config cfg{true, W, C};
        const int row = w ? ring::translate(cfg, pos, M) : pos;
        // A periodic prefix is identical in the mirrored ring and the linear oracle,
        // even when the batch straddles the point where ring_shift changes.
        for (auto& x : {tree, serial}) for (int r : {0, C}) write(x, prefix_k, prefix_v, C, r);
        for (const auto& shape : shapes) {
            df::DdTreePlan plan;
            plan.n = M;
            std::copy_n(shape, M, plan.parent);
            df::finalize_tree_plan(plan);
            const auto meta = tree_device_meta(plan);
            const int rope_dim = pos == 130 || pos == C + W + 1 ? HD / 2 : HD;
            q.copy(q0, tq, M * QD);
            q.copy(q0, sq, M * QD);
            q.copy(k0, tk, M * KD);
            q.copy(k0, sk, M * KD);
            q.memset(to, 0xff, M * QD * sizeof(float));
            if constexpr (Q8) {
                launch_head_rmsnorm(q, tq, qn, M, NH, HD, eps);
                launch_head_rmsnorm(q, tk, kn, M, NK, HD, eps);
                if (w) {
                    launch_rope_tree(q, tq, M, NH, HD, rope_dim, pos, theta, meta);
                    launch_rope_tree(q, tk, M, NK, HD, rope_dim, pos, theta, meta);
                }
                write(tree, tk, v, M, row);
                if (w) ring::launch_mirror(q, true, tree.k_q8, tree.v_q8, tree.k_sc, tree.v_sc, row, M, C, KD);
            } else {
                launch_qk_prep_tree(q, tq, tk, v, qn, kn, tree.k_f16, tree.v_f16, M, NH, NK, HD, eps,
                                    w != 0, pos, theta, row, w ? C : 0, meta);
            }
            launch_muse_gqa_tree<Q8>(q, splitk_ws, tq, tree.k_f16, tree.v_f16, tree.k_q8, tree.k_sc, tree.v_q8, tree.v_sc,
                                     to, M, row, NH, NK, HD, scale, w, meta);
            // DFS guarantees slots below d still hold exactly the current ancestors.
            for (int m = 0; m < M; ++m) {
                const int p = pos + plan.depth[m];
                auto *a = sq + m * QD, *b = sk + m * KD, *c = v + m * KD, *out = so + m * QD;
                const auto& x = serial;
                if constexpr (Q8) {
                    launch_head_rmsnorm(q, a, qn, 1, NH, HD, eps);
                    launch_head_rmsnorm(q, b, kn, 1, NK, HD, eps);
                    if (w) {
                        launch_rope(q, a, 1, NH, HD, rope_dim, p, theta, false);
                        launch_rope(q, b, 1, NK, HD, rope_dim, p, theta, false);
                    }
                    write(x, b, c, 1, p);
                } else {
                    launch_qk_prep(q, a, b, c, qn, kn, x.k_f16, x.v_f16, 1, NH, NK, HD, eps,
                                   w != 0, p, theta, p, 0);
                    q.copy(x.k_f16 + p * KD, snapshots + m * KD, KD);
                    q.copy(x.v_f16 + p * KD, snapshots + span + m * KD, KD);
                    if (w) {
                        const int twin = (row + m) ^ C;
                        q.copy(tree.k_f16 + twin * KD, snapshots + 4 * span + m * KD, KD);
                        q.copy(tree.v_f16 + twin * KD, snapshots + 5 * span + m * KD, KD);
                    }
                }
                // The two M=1 HD128 branches of launch_gqa_attn_impl, without instantiating other head sizes.
                if (!detail::gqa_splitk_enabled() || !detail::launch_gqa_splitk_hd<Q8, HD>(
                        q, a, x.k_f16, x.v_f16, x.k_q8, x.k_sc, x.v_q8, x.v_sc, out, 1, p, NH, NK, scale, w,
                        splitk_ws.data(), splitk_ws.capacity_floats(), ::b70::prof_emit))
                    launch_gqa_attn_kernel<Q8, 16, false>(q, a, x.k_f16, x.v_f16, x.k_q8, x.k_sc, x.v_q8, x.v_sc,
                                                         out, 1, p, nullptr, nullptr, 0, NH, NK, HD, scale, w);
            }
            auto compare = [&](float* actual, float* expected, int n, const char* part) {
                std::vector<float> a(n), b(n);
                q.copy(actual, a.data(), n);
                q.copy(expected, b.data(), n).wait_and_throw();
                exact(a.data(), b.data(), n, part);
            };
            try {
                compare(tq, sq, M * QD, "Q");
                compare(tk, sk, M * KD, "K");
                compare(to, so, M * QD, "attention");
                if constexpr (!Q8) {
                    q.copy(tree.k_f16 + row * KD, snapshots + 2 * span, span);
                    q.copy(tree.v_f16 + row * KD, snapshots + 3 * span, span);
                    std::vector<sycl::half> kv((w ? 6 : 4) * span);
                    q.copy(snapshots, kv.data(), kv.size()).wait_and_throw();
                    exact(kv.data(), kv.data() + 2 * span, 2 * span, "FP16 KV");
                    if (w) exact(kv.data(), kv.data() + 4 * span, 2 * span, "FP16 KV twins");
                }
            } catch (...) {
                std::fprintf(stderr, "q8=%d window=%d pos=%d case=%d\n", Q8, w, pos, cases);
                throw;
            }
            ++cases;
        }
    }
    std::printf("ATTENTION q8=%d window=%d trees=%d rows=%d checks=%zu\n", Q8, w, cases, cases * M, checked - before);
}
} // namespace gpu
#endif

int main() try {
#ifdef B70_SHARED_HOST_ONLY
    return host_tests();
#else
    if (!std::getenv("ZE_AFFINITY_MASK") || std::strcmp(std::getenv("ZE_AFFINITY_MASK"), "5") ||
        !std::getenv("ONEAPI_DEVICE_SELECTOR") || std::strcmp(std::getenv("ONEAPI_DEVICE_SELECTOR"), "level_zero:gpu"))
        throw std::runtime_error("Card 5 Level Zero only");
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const bool split = b70::detail::gqa_splitk_enabled();
    if (split) {
        gpu::lattice(q);
        gpu::compact<false>(q);
        gpu::compact<true>(q);
    }
    for (int w : {0, gpu::W}) {
        gpu::attention<false>(q, w);
        gpu::attention<true>(q, w);
    }
    q.wait_and_throw();
    std::printf("MUSE_W24J_GPU_PASS splitk=%d checks=%zu\n", split, gpu::checked);
    return 0;
#endif
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
