// Wave-22C Track B: standalone Card-4 gate for the 0-ULP tree-masked DSV41 MLA verify
// (xe2_dsv41_tree_attn.hpp). Host-only build (-DB70_SHARED_HOST_ONLY=1, g++) runs the tree
// descriptor / window-plan / commit-mapping validator.
// --gpu --run=N              guards, per-branch 0-ULP parity vs attend_and_update_window, cold-DRAM ABBA
// --gpu --abba-only --run=N  cold-DRAM ABBA only (second fresh process)
#include "xe2_dsv41_tree_attn.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_attn;

struct TreeCase {
    const char* name;
    std::vector<int> parent;
};
const std::vector<TreeCase>& trees() {
    static const std::vector<TreeCase> t = {
        {"root1", {-1}},
        {"chain2", {-1, 0}},
        {"chain3", {-1, 0, 1}},
        {"chain4", {-1, 0, 1, 2}},
        {"chain5", {-1, 0, 1, 2, 3}},
        {"chain6", {-1, 0, 1, 2, 3, 4}},
        {"chain7", {-1, 0, 1, 2, 3, 4, 5}},
        {"chain8", {-1, 0, 1, 2, 3, 4, 5, 6}},
        {"fork_1_2_2", {-1, 0, 0, 1, 2}},
        {"dspark6", {-1, 0, 0, 1, 1, 2}},
        {"wide8", {-1, 0, 0, 0, 1, 1, 2, 3}},
        {"star8", {-1, 0, 0, 0, 0, 0, 0, 0}},
        {"deep8", {-1, 0, 1, 1, 2, 3, 5, 6}},
        {"nonbfs8", {-1, 0, 1, 0, 3, 2, 0, 4}},
    };
    return t;
}
} // namespace

#ifdef B70_SHARED_HOST_ONLY
int main() {
    size_t checks = 0;
    auto req = [&](bool ok, const char* msg) {
        ++checks;
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            std::exit(1);
        }
    };
    auto throws = [&](auto&& fn, const char* msg) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument&) { threw = true; }
        req(threw, msg);
    };
    static_assert(tree_nth_set_bit(0b10110010u, 0) == 1 && tree_nth_set_bit(0b10110010u, 3) == 7 &&
                  tree_nth_set_bit(0b10110010u, 4) == -1 && tree_nth_set_bit(0, 0) == -1, "nth set bit");
    for (const auto& tc : trees()) {
        const auto t = make_tree_mask(tc.parent.data(), int(tc.parent.size()));
        req(tree_mask_valid(t), "valid tree");
        for (int m = 0; m < t.M; ++m) {
            // Independent ancestor walk.
            uint32_t mask = 0;
            int depth = -1;
            for (int a = m; a >= 0; a = tc.parent[a]) { mask |= 1u << a; ++depth; }
            req(t.ancestor_mask[m] == mask && t.depth[m] == depth, "mask/depth vs parent walk");
            for (int o = 0; o < t.M; ++o) {
                bool anc = false;
                for (int a = m; a >= 0; a = tc.parent[a]) anc |= a == o;
                req(bool((t.ancestor_mask[m] >> o) & 1u) == anc, "mask excludes siblings/other branches");
            }
            int path[kMaxTreeM];
            const int n = tree_path(t, m, path);
            req(n == depth + 1 && path[0] == 0 && path[n - 1] == m, "path endpoints");
            for (int k = 1; k < n; ++k) req(tc.parent[path[k]] == path[k - 1] && t.depth[path[k]] == k, "path chain");
            req(tree_path_valid(t, path, n), "path accepted");
            for (int k = 1; k <= n; ++k) req(tree_path_valid(t, path, k), "prefix accepted");
            req(((tree_pack_masks(t) >> (8 * m)) & 0xff) == mask, "packed mask");
            req(((tree_pack_depths(t) >> (4 * m)) & 15u) == uint32_t(depth), "packed depth");
            const uint32_t pp = tree_pack_path(path, n);
            for (int k = 0; k < n; ++k) req(int((pp >> (3 * k)) & 7u) == path[k], "packed path");
            // Window plan == last row of the linear reference rollout of this branch.
            for (int pos0 : {0, 1, 5, 120, 125, 127, 128, 129, 200, 4096, 4133}) {
                const auto plan = tree_window_plan(pos0, depth);
                const int prev = std::min(pos0, kSwa - 1);
                const int len = std::min(kSwa, pos0 + depth + 1);
                req(plan.len == len && plan.pos == pos0 + depth && plan.ctx >= 0 && plan.ctx <= prev, "plan bounds");
                for (int j = 0; j < len; ++j) {
                    const int r = prev + depth + 1 - len + j; // reference scratch row
                    if (r < prev) {
                        req(j < plan.ctx && ((plan.first + j) & (kSwa - 1)) == (pos0 - prev + r) % kSwa &&
                            plan.first + j < pos0, "context row == reference ring row");
                    } else {
                        req(j >= plan.ctx && path[j - plan.ctx] == path[r - prev], "tree row == reference branch row");
                    }
                }
                // Commit slots == reference ring update of the branch.
                std::vector<int> ref_ring(kSwa, -1), tree_ring(kSwa, -1);
                for (int s = 0; s < n; ++s) ref_ring[(pos0 + s) % kSwa] = path[s];
                for (int s = 0; s < n; ++s) tree_ring[size_t((pos0 + s) % kSwa)] = int((pp >> (3 * s)) & 7u);
                req(ref_ring == tree_ring, "commit slots");
            }
        }
        // Sibling jumps are not paths.
        if (t.M >= 3 && tc.parent[2] == 0) {
            const int bad[2] = {1, 2};
            req(!tree_path_valid(t, bad, 2), "non-root start rejected");
            const int jump[3] = {0, 1, 2};
            req(!tree_path_valid(t, jump, 3), "sibling jump rejected");
        }
    }
    throws([] { (void)make_tree_mask({}); }, "M=0");
    throws([] { (void)make_tree_mask({-1, 0, 1, 2, 3, 4, 5, 6, 7}); }, "M=9");
    throws([] { (void)make_tree_mask({0}); }, "root parent 0");
    throws([] { (void)make_tree_mask({-1, 1}); }, "self parent");
    throws([] { (void)make_tree_mask({-1, 2, 0}); }, "forward parent");
    throws([] { (void)make_tree_mask({-1, -1}); }, "second root");
    auto t = make_tree_mask({-1, 0, 0});
    t.ancestor_mask[2] |= 2u;
    req(!tree_mask_valid(t), "corrupted mask (sibling bit)");
    t = make_tree_mask({-1, 0, 0});
    t.depth[2] = 2;
    req(!tree_mask_valid(t), "corrupted depth");
    t = make_tree_mask({-1, 0, 0});
    t.parent_idx[5] = 1;
    req(!tree_mask_valid(t), "garbage past M");
    req(!tree_path_valid(t, nullptr, 1), "null path");
    const int over[4] = {0, 1, 1, 1};
    req(!tree_path_valid(t, over, 4), "n_acc > M");
    const int zero[1] = {0};
    req(!tree_path_valid(t, zero, 0), "n_acc = 0");
    std::printf("CPU W22C tree host checks=%zu trees=%zu failures=0\n", checks, trees().size());
    return 0;
}
#else

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t kRingHalfs = size_t(kSwa) * kHeadDim;
constexpr size_t kNodeOut = size_t(kHeads) * kHeadDim;
constexpr size_t kMaxOut = size_t(kMaxTreeM) * kNodeOut;
constexpr size_t kFlushBytes = size_t(256) << 20;
constexpr int kBenchPos = 4096;
constexpr std::array kPos{0, 5, 125, 128, 4096, 4133};
constexpr int kMaxCompRows = 4133 + kMaxTreeM;

void require_ok(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
uint32_t xorshift(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
float random_float(uint32_t& s, float scale) { return float(int32_t(xorshift(s) >> 8) - 8388608) * (scale / 8388608.0f); }
float edge_float(size_t i, float v) {
    if (i % 509 == 0) return -0.0f;
    if (i % 521 == 0) return std::numeric_limits<float>::denorm_min();
    if (i % 523 == 0) return -std::numeric_limits<float>::denorm_min();
    if (i % 541 == 0) return 65504.0f / 64; // large but finite after the FP16 staging
    return v;
}

template<class T>
struct Device {
    sycl::queue& q;
    size_t n;
    T* p;
    Device(sycl::queue& q_, size_t count) : q(q_), n(count),
        p(sycl::aligned_alloc_device<T>(256, std::max<size_t>(count, 1), q_)) {
        require_ok(p != nullptr, "device allocation failed");
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { try { q.wait(); } catch (...) {} sycl::free(p, q); }
    void upload(const T* src, size_t count) {
        require_ok(count <= n, "long upload");
        if (count) q.memcpy(p, src, count * sizeof(T)).wait_and_throw();
    }
    std::vector<T> read(size_t count, size_t offset = 0) const {
        require_ok(offset + count <= n, "read past allocation");
        std::vector<T> dst(count);
        if (count) q.memcpy(dst.data(), p + offset, count * sizeof(T)).wait_and_throw();
        return dst;
    }
};

template<class T>
void exact(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    require_ok(a.size() == b.size(), what + ": size mismatch");
    if (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T))) {
        size_t i = 0;
        while (i < a.size() && !std::memcmp(&a[i], &b[i], sizeof(T))) ++i;
        throw std::runtime_error(what + ": memcmp mismatch at element " + std::to_string(i));
    }
}

struct Parity {
    sycl::queue& q;
    Device<float> query, kv, sinks, out_tree, br_query, br_kv, out_ref;
    Device<sycl::half> comp, initial, ring_tree, ring_ref, ring_commit, scratch_tree, scratch_ref;
    Device<int32_t> topk, br_topk;
    std::vector<sycl::half> initial_host;
    size_t tree_cases = 0, node_checks = 0, path_row_checks = 0, ring_checks = 0, immutable_checks = 0,
           stage_checks = 0, output_values = 0, ring_values = 0, ref_calls = 0;

    explicit Parity(sycl::queue& q_) : q(q_),
        query(q_, kMaxOut), kv(q_, size_t(kMaxTreeM) * kHeadDim), sinks(q_, kHeads), out_tree(q_, kMaxOut),
        br_query(q_, kMaxOut), br_kv(q_, size_t(kMaxTreeM) * kHeadDim), out_ref(q_, kMaxOut),
        comp(q_, size_t(kMaxCompRows) * kCompRowHalfs), initial(q_, kRingHalfs), ring_tree(q_, kRingHalfs),
        ring_ref(q_, kRingHalfs), ring_commit(q_, kRingHalfs), scratch_tree(q_, size_t(kMaxTreeM) * kHeadDim),
        scratch_ref(q_, size_t(kMaxTreeM + kSwa) * kHeadDim), topk(q_, size_t(kMaxTreeM) * kTopK),
        br_topk(q_, size_t(kMaxTreeM) * kTopK) {
        uint32_t state = 0x22c0bu;
        initial_host.resize(kRingHalfs);
        for (size_t i = 0; i < initial_host.size(); ++i)
            initial_host[i] = sycl::half(edge_float(i, random_float(state, 2.0f)));
        initial.upload(initial_host.data(), kRingHalfs);
        std::vector<float> s(kHeads);
        for (size_t i = 0; i < s.size(); ++i) s[i] = edge_float(i, random_float(state, 4.0f));
        sinks.upload(s.data(), s.size());
        std::vector<sycl::half> h(comp.n);
        for (size_t i = 0; i < h.size(); ++i) h[i] = sycl::half(edge_float(i, random_float(state, 1.5f)));
        comp.upload(h.data(), h.size());
    }

    void verify(const TreeCase& tc, int pos0, int ratio, int k_sel) {
        const auto tree = make_tree_mask(tc.parent.data(), int(tc.parent.size()));
        const int M = tree.M, selected = ratio ? k_sel : 0;
        const int n_comp = selected ? (pos0 + tree_max_depth(tree) + 1) / ratio : 0;
        uint32_t state = 0x22c1u + uint32_t(tree_cases * 131 + M * 17 + ratio * 7 + k_sel + pos0);
        std::vector<float> f(size_t(M) * kNodeOut);
        for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 0.375f));
        query.upload(f.data(), f.size());
        f.resize(size_t(M) * kHeadDim);
        for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 1.5f));
        kv.upload(f.data(), f.size());
        std::vector<int32_t> ids(size_t(M) * selected);
        for (int m = 0; m < M; ++m) {
            const int visible = ratio ? (pos0 + tree.depth[m] + 1) / ratio : 0;
            for (int j = 0; j < selected; ++j) {
                int id = -1;
                switch ((j + m) & 7) {
                case 0: case 1: case 4: id = visible ? int(uint32_t(j * 37 + m * 11) % uint32_t(visible)) : -1; break;
                case 2: id = -1; break;
                case 3: id = visible + 3; break;  // beyond this node's visibility
                case 5: id = n_comp + 7; break;   // beyond every node's visibility
                case 6: id = j && visible ? ids[size_t(m) * selected + j - 1] : -1; break;
                case 7: id = visible ? visible - 1 : -1; break;
                }
                ids[size_t(m) * selected + j] = id;
            }
        }
        topk.upload(ids.data(), ids.size());
        const sycl::half* comp_p = ratio ? comp.p : nullptr;
        const int32_t* topk_p = ratio ? topk.p : nullptr;
        const std::string label = std::string(tc.name) + " pos0=" + std::to_string(pos0) + " ratio=" +
                                  std::to_string(ratio) + " k=" + std::to_string(k_sel);
        const size_t out_n = size_t(M) * kNodeOut;

        std::vector<std::vector<float>> tree_out;
        for (int fuse : {kMaxTreeM, 0, kTreeFuseDeropeMaxM}) {
            q.memcpy(ring_tree.p, initial.p, kRingHalfs * sizeof(sycl::half));
            q.memset(out_tree.p, 0x5a, out_n * sizeof(float));
            const RawWindowCache cache{ring_tree.p, kRingHalfs * sizeof(sycl::half)};
            attend_window_tree(q, cache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, tree, ratio,
                               scratch_tree.p, out_tree.p, fuse);
            tree_out.push_back(out_tree.read(out_n));
            exact(initial_host, ring_tree.read(kRingHalfs), label + " fuse<=" + std::to_string(fuse) +
                                                                 ": ring_f16 written during verify");
            ++immutable_checks;
        }
        exact(tree_out[0], tree_out[1], label + ": fused vs unfused de-RoPE");
        exact(tree_out[0], tree_out[2], label + ": default vs fused de-RoPE");

        for (int node = 0; node < M; ++node) {
            int path[kMaxTreeM];
            const int n = tree_path(tree, node, path);
            for (int i = 0; i < n; ++i) {
                q.memcpy(br_query.p + size_t(i) * kNodeOut, query.p + size_t(path[i]) * kNodeOut, kNodeOut * sizeof(float));
                q.memcpy(br_kv.p + size_t(i) * kHeadDim, kv.p + size_t(path[i]) * kHeadDim, kHeadDim * sizeof(float));
                if (selected)
                    q.memcpy(br_topk.p + size_t(i) * selected, topk.p + size_t(path[i]) * selected,
                             size_t(selected) * sizeof(int32_t));
            }
            q.memcpy(ring_ref.p, initial.p, kRingHalfs * sizeof(sycl::half));
            q.memset(out_ref.p, 0xa5, size_t(n) * kNodeOut * sizeof(float));
            RawWindowCache ref_cache{ring_ref.p, kRingHalfs * sizeof(sycl::half)};
            attend_and_update_window(q, ref_cache, br_query.p, br_kv.p, sinks.p, comp_p, ratio ? br_topk.p : nullptr,
                                     k_sel, pos0, n, ratio, scratch_ref.p, out_ref.p, true, true);
            ++ref_calls;
            const auto want = out_ref.read(size_t(n) * kNodeOut);
            const std::string nl = label + " node=" + std::to_string(node) + " depth=" + std::to_string(n - 1);
            for (int i = 0; i < n; ++i) {
                const std::vector<float> ref_row(want.begin() + size_t(i) * kNodeOut, want.begin() + size_t(i + 1) * kNodeOut);
                const std::vector<float> tree_row(tree_out[0].begin() + size_t(path[i]) * kNodeOut,
                                                  tree_out[0].begin() + size_t(path[i] + 1) * kNodeOut);
                exact(ref_row, tree_row, nl + " branch_row=" + std::to_string(i) + " attn_out");
                ++(i == n - 1 ? node_checks : path_row_checks);
                output_values += kNodeOut;
            }
            // Staged FP16 rows are the reference's staged rows.
            const int prev = std::min(pos0, kSwa - 1);
            const auto ref_stage = scratch_ref.read(size_t(n) * kHeadDim, size_t(prev) * kHeadDim);
            const auto tree_stage = scratch_tree.read(size_t(M) * kHeadDim);
            for (int i = 0; i < n; ++i)
                exact(std::vector<sycl::half>(ref_stage.begin() + size_t(i) * kHeadDim, ref_stage.begin() + size_t(i + 1) * kHeadDim),
                      std::vector<sycl::half>(tree_stage.begin() + size_t(path[i]) * kHeadDim,
                                              tree_stage.begin() + size_t(path[i] + 1) * kHeadDim),
                      nl + " staged FP16 row");
            ++stage_checks;
            // Accept this branch: commit from the tree verify's FP16 rows onto the clean ring.
            q.memcpy(ring_commit.p, initial.p, kRingHalfs * sizeof(sycl::half));
            RawWindowCache commit_cache{ring_commit.p, kRingHalfs * sizeof(sycl::half)};
            commit_window_tree_path(q, commit_cache, scratch_tree.p, tree, path, n, pos0);
            exact(ring_ref.read(kRingHalfs), ring_commit.read(kRingHalfs), nl + " accepted raw_cache.ring_f16");
            ++ring_checks;
            ring_values += kRingHalfs;
        }
        ++tree_cases;
    }
};

void guards(sycl::queue& q, Parity& b, int& checks) {
    auto expect_throw = [&](auto&& fn, const char* what) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument&) { threw = true; }
        require_ok(threw, what);
        ++checks;
    };
    const auto tree = make_tree_mask({-1, 0, 0, 1, 2});
    const RawWindowCache cache{b.ring_tree.p, kRingHalfs * sizeof(sycl::half)};
    auto call = [&](const Dsv41TreeMask& t, int ratio, int k_sel, int pos0, const int32_t* topk, float* out) {
        attend_window_tree(q, cache, b.query.p, b.kv.p, b.sinks.p, b.comp.p, topk, k_sel, pos0, t, ratio,
                           b.scratch_tree.p, out);
    };
    auto bad = tree;
    bad.ancestor_mask[4] |= 2u; // sibling-branch bit
    expect_throw([&] { call(bad, 1, 128, 0, b.topk.p, b.out_tree.p); }, "corrupted ancestor mask accepted");
    Dsv41TreeMask empty;
    expect_throw([&] { call(empty, 1, 128, 0, b.topk.p, b.out_tree.p); }, "M=0 tree accepted");
    expect_throw([&] { call(tree, 3, 128, 0, b.topk.p, b.out_tree.p); }, "ratio=3 accepted");
    expect_throw([&] { call(tree, 1, 513, 0, b.topk.p, b.out_tree.p); }, "k_sel=513 accepted");
    expect_throw([&] { call(tree, 1, -1, 0, b.topk.p, b.out_tree.p); }, "k_sel=-1 accepted");
    expect_throw([&] { call(tree, 1, 128, -1, b.topk.p, b.out_tree.p); }, "pos0=-1 accepted");
    expect_throw([&] { call(tree, 1, 128, 64, nullptr, b.out_tree.p); }, "null topk with selected > 0 accepted");
    expect_throw([&] { call(tree, 1, 128, 64, b.topk.p, b.query.p); }, "output overlapping q_rot accepted");
    expect_throw([&] {
        attend_window_tree(q, cache, b.query.p, b.kv.p, b.sinks.p, nullptr, nullptr, 0, 64, tree, 0,
                           b.ring_tree.p, b.out_tree.p);
    }, "scratch overlapping ring accepted");
    sycl::queue ooo(q.get_device());
    expect_throw([&] {
        attend_window_tree(ooo, cache, b.query.p, b.kv.p, b.sinks.p, nullptr, nullptr, 0, 64, tree, 0,
                           b.scratch_tree.p, b.out_tree.p);
    }, "out-of-order queue accepted");
    RawWindowCache wcache{b.ring_tree.p, kRingHalfs * sizeof(sycl::half)};
    const int sibling_jump[3] = {0, 1, 2}, not_root[2] = {1, 3}, full[3] = {0, 1, 3};
    expect_throw([&] { commit_window_tree_path(q, wcache, b.scratch_tree.p, tree, sibling_jump, 3, 0); },
                 "sibling jump committed");
    expect_throw([&] { commit_window_tree_path(q, wcache, b.scratch_tree.p, tree, not_root, 2, 0); },
                 "non-root path committed");
    expect_throw([&] { commit_window_tree_path(q, wcache, b.scratch_tree.p, tree, full, 6, 0); },
                 "n_acc > M committed");
    expect_throw([&] { commit_window_tree_path(q, wcache, b.ring_tree.p + kHeadDim, tree, full, 3, 0); },
                 "commit source overlapping ring accepted");
    expect_throw([&] { commit_window_tree_path(ooo, wcache, b.scratch_tree.p, tree, full, 3, 0); },
                 "commit on out-of-order queue accepted");
    // ratio == 0 with null comp/topk is the production call shape: must not throw.
    attend_window_tree(q, cache, b.query.p, b.kv.p, b.sinks.p, nullptr, nullptr, 512, 64, tree, 0,
                       b.scratch_tree.p, b.out_tree.p);
    ++checks;
    q.wait_and_throw();
    std::printf("GUARDS checks=%d failures=0\n", checks);
}

enum class Arm { ref6, ref8, tree6, tree8, tree6_fused, tree6_unfused, tree8_fused, tree8_unfused };
const char* arm_name(Arm a) {
    switch (a) {
    case Arm::ref6: return "REF_CHAIN6";
    case Arm::ref8: return "REF_CHAIN8";
    case Arm::tree6: return "TREE6";
    case Arm::tree8: return "TREE8";
    case Arm::tree6_fused: return "TREE6_FUSED";
    case Arm::tree6_unfused: return "TREE6_UNFUSED";
    case Arm::tree8_fused: return "TREE8_FUSED";
    case Arm::tree8_unfused: return "TREE8_UNFUSED";
    }
    return "INVALID";
}
int arm_m(Arm a) { return (a == Arm::ref6 || a == Arm::tree6 || a == Arm::tree6_fused || a == Arm::tree6_unfused) ? 6 : 8; }

// One independent buffer set; the M=6 tree is dspark6, the M=8 tree is wide8.
struct BenchSlot {
    sycl::queue& q;
    int k_sel, ratio;
    Dsv41TreeMask t6, t8;
    Device<float> query, kv, sinks, out;
    Device<sycl::half> comp, ring, scratch;
    Device<int32_t> topk;

    BenchSlot(sycl::queue& q_, int k_, int ratio_, int slot) : q(q_), k_sel(k_), ratio(ratio_),
        t6(make_tree_mask({-1, 0, 0, 1, 1, 2})), t8(make_tree_mask({-1, 0, 0, 0, 1, 1, 2, 3})),
        query(q_, kMaxOut), kv(q_, size_t(kMaxTreeM) * kHeadDim), sinks(q_, kHeads), out(q_, kMaxOut),
        comp(q_, size_t(ratio_ && k_ ? kBenchPos + kMaxTreeM : 1) * kCompRowHalfs), ring(q_, kRingHalfs),
        scratch(q_, size_t(kMaxTreeM + kSwa) * kHeadDim), topk(q_, size_t(kMaxTreeM) * (ratio_ ? k_ : 0)) {
        uint32_t state = 0x22c5u + uint32_t(slot * 1009 + ratio_ * 7 + k_);
        std::vector<float> f(query.n);
        for (float& x : f) x = random_float(state, 0.375f);
        query.upload(f.data(), f.size());
        f.resize(kv.n);
        for (float& x : f) x = random_float(state, 1.5f);
        kv.upload(f.data(), f.size());
        f.resize(kHeads);
        for (float& x : f) x = random_float(state, 4.0f);
        sinks.upload(f.data(), f.size());
        std::vector<sycl::half> h(comp.n);
        for (auto& x : h) x = sycl::half(random_float(state, 1.5f));
        comp.upload(h.data(), h.size());
        h.resize(kRingHalfs);
        for (auto& x : h) x = sycl::half(random_float(state, 2.0f));
        ring.upload(h.data(), h.size());
        std::vector<int32_t> ids(topk.n);
        const int sel = ratio ? k_sel : 0;
        for (int m = 0; m < kMaxTreeM && sel; ++m) {
            const int visible = (kBenchPos + m + 1) / ratio;
            for (int j = 0; j < sel; ++j) ids[size_t(m) * sel + j] = int(uint32_t(j * 37 + m * 11) % uint32_t(visible));
        }
        topk.upload(ids.data(), ids.size());
    }
    void run(Arm arm) {
        const sycl::half* comp_p = ratio ? comp.p : nullptr;
        const int32_t* topk_p = ratio ? topk.p : nullptr;
        RawWindowCache cache{ring.p, kRingHalfs * sizeof(sycl::half)};
        // The reference rewrites ring slots 4096..4103 % 128 = 0..7 with the same kv rows every sample,
        // so the ring is identical across samples; the tree verify never writes it.
        switch (arm) {
        case Arm::ref6: case Arm::ref8:
            attend_and_update_window(q, cache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, kBenchPos, arm_m(arm),
                                     ratio, scratch.p, out.p, true, true);
            break;
        default: {
            const int fuse = (arm == Arm::tree6_fused || arm == Arm::tree8_fused) ? kMaxTreeM
                           : (arm == Arm::tree6_unfused || arm == Arm::tree8_unfused) ? 0 : kTreeFuseDeropeMaxM;
            attend_window_tree(q, cache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, kBenchPos,
                               arm_m(arm) == 6 ? t6 : t8, ratio, scratch.p, out.p, fuse);
        }
        }
    }
};

struct Flusher {
    sycl::queue& q;
    Device<uint8_t> buf;
    int phase = 0;
    explicit Flusher(sycl::queue& q_) : q(q_), buf(q_, kFlushBytes) {}
    void flush() { q.memset(buf.p, (phase++ & 1) ? 0x3c : 0xc3, kFlushBytes).wait_and_throw(); }
};

void abba(sycl::queue& q, Flusher& fl, std::vector<std::unique_ptr<BenchSlot>>& ws, int run, int ratio, int k_sel,
          Arm a, Arm b) {
    auto sample = [&](Arm arm) {
        fl.flush();
        q.wait_and_throw();
        const auto begin = Clock::now();
        for (auto& w : ws) w->run(arm);
        q.wait_and_throw();
        return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    };
    (void)sample(a);
    (void)sample(b);
    for (int rep = 0; rep < 3; ++rep) {
        const long long a1 = sample(a), b1 = sample(b), b2 = sample(b), a2 = sample(a);
        std::printf("ABBA run=%d ratio=%d k=%d A=%s B=%s slots=%zu rep=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld\n",
                    run, ratio, k_sel, arm_name(a), arm_name(b), ws.size(), rep, a1, b1, b2, a2);
        std::fflush(stdout);
    }
}

void gpu_main(bool parity, int run) {
    const sycl::device dev{sycl::gpu_selector_v};
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require_ok(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
               dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
               "expected Card 4 B70 (a3), got " + pci);
    const size_t free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require_ok(free_bytes >= (4ull << 30), "less than 4 GiB free on Card 4");
    std::printf("Card 4 PCI %s free_GiB=%.1f run=%d\n", pci.c_str(), double(free_bytes) / double(1ull << 30), run);
    sycl::queue q(dev, sycl::property::queue::in_order{});
    if (parity) {
        Parity b(q);
        int guard_checks = 0;
        guards(q, b, guard_checks);
        for (const auto& tc : trees()) {
            for (int pos0 : kPos)
                for (int ratio : {0, 1, 2})
                    for (int k_sel : {0, 128, 512}) b.verify(tc, pos0, ratio, k_sel);
            std::printf("PARITY_PROGRESS tree=%s M=%zu tree_cases=%zu exact=1\n", tc.name, tc.parent.size(), b.tree_cases);
            std::fflush(stdout);
        }
        std::printf("GPU tree_cases=%zu node_checks=%zu path_row_checks=%zu ring_checks=%zu immutable_checks=%zu "
                    "stage_checks=%zu ref_calls=%zu output_values=%zu ring_values=%zu guards=%d failures=0\n",
                    b.tree_cases, b.node_checks, b.path_row_checks, b.ring_checks, b.immutable_checks,
                    b.stage_checks, b.ref_calls, b.output_values, b.ring_values, guard_checks);
        std::fflush(stdout);
    }
    Flusher fl(q);
    int cells = 0;
    for (auto [ratio, k_sel] : {std::pair{0, 0}, std::pair{1, 512}, std::pair{2, 512}, std::pair{2, 128}}) {
        std::vector<std::unique_ptr<BenchSlot>> ws;
        for (int s = 0; s < 16; ++s) ws.emplace_back(std::make_unique<BenchSlot>(q, k_sel, ratio, s));
        abba(q, fl, ws, run, ratio, k_sel, Arm::tree6, Arm::tree8);
        abba(q, fl, ws, run, ratio, k_sel, Arm::ref6, Arm::tree6);
        abba(q, fl, ws, run, ratio, k_sel, Arm::ref8, Arm::tree8);
        abba(q, fl, ws, run, ratio, k_sel, Arm::tree6_unfused, Arm::tree6_fused);
        abba(q, fl, ws, run, ratio, k_sel, Arm::tree8_unfused, Arm::tree8_fused);
        ++cells;
    }
    std::printf("ABBA_DONE run=%d cells=%d failures=0\n", run, cells);
}

} // namespace

int main(int argc, char** argv) try {
    bool gpu = false, abba_only = false;
    int run = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--gpu")) gpu = true;
        else if (!std::strcmp(argv[i], "--abba-only")) abba_only = true;
        else if (!std::strncmp(argv[i], "--run=", 6)) run = std::atoi(argv[i] + 6);
        else throw std::runtime_error(std::string("unknown argument ") + argv[i]);
    }
    require_ok(gpu && run >= 1, "usage: test_dsv41_w22c_tree_mla_gpu --gpu [--abba-only] --run=N");
    gpu_main(!abba_only, run);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
#endif
